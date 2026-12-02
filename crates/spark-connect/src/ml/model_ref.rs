// SPDX-License-Identifier: Apache-2.0
//! Session-owned references to models and other cached ML objects.

use super::{fit_warning_of, operator_transform, transform_of, with_transform_input, Params};
use crate::dataframe::DataFrame;
use crate::plan::RelationOwner;
use crate::session::SparkSession;
use spark_connect_proto as proto;
use std::sync::Arc;

/// A server-side ML object: a fitted model, or another object that a fetch returns (a submodel, a
/// tree of an ensemble), shared by its clones and by every DataFrame whose plan reads it (through
/// the [`RelationOwner`] of their plans). The last owner to drop deletes the cached object on the
/// server, as PySpark's `RemoteModelRef` does; of an object that this client does not own
/// ([`MlRef::of_reference`]), it runs the release of the object's owner instead.
#[derive(Debug, Clone)]
pub struct MlRef(pub(super) Arc<CachedModelRef>);

/// The name of [`MlRef`] in the code of the models, which caches them.
pub(super) type CachedModel = MlRef;

pub(super) struct CachedModelRef {
    model_ref: proto::ObjectRef,
    session: SparkSession,
    /// The warning that the server sent with the model of a fit (see [`MlRef::fit_warning`]).
    fit_warning: Option<String>,
    /// The release of an object that this client does not own, which the drop runs in place of
    /// the deletion of the object (see [`MlRef::of_reference`]).
    release: Option<Box<dyn FnOnce() + Send + Sync>>,
    /// Whether the drop keeps the object on the server (see [`MlRef::keep`]).
    kept: std::sync::atomic::AtomicBool,
    /// Whether the object was deleted before the drop, which then deletes nothing (see
    /// [`MlRef::release`]).
    released: std::sync::atomic::AtomicBool,
}

impl std::fmt::Debug for CachedModelRef {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("CachedModelRef")
            .field("model_ref", &self.model_ref)
            .finish_non_exhaustive()
    }
}

impl Drop for CachedModelRef {
    fn drop(&mut self) {
        if *self.kept.get_mut() || *self.released.get_mut() {
            return;
        }
        if let Some(release) = self.release.take() {
            release();
            return;
        }
        // Sent without waiting, and its errors (a stopped session, a closed channel) are
        // ignored, as PySpark ignores them when it releases a model.
        drop(
            self.session
                .release_ml_objects(vec![self.model_ref.clone()]),
        );
    }
}

impl CachedModel {
    pub(super) fn from_info(
        info: &proto::ml_command_result::MlOperatorInfo,
        session: &SparkSession,
        estimator: &str,
    ) -> spark_connect_core::error::Result<Self> {
        match &info.r#type {
            Some(proto::ml_command_result::ml_operator_info::Type::ObjRef(reference))
                if !reference.id.is_empty() =>
            {
                Ok(Self(Arc::new(CachedModelRef {
                    model_ref: reference.clone(),
                    session: session.clone(),
                    fit_warning: fit_warning_of(info).map(str::to_string),
                    release: None,
                    kept: Default::default(),
                    released: Default::default(),
                })))
            }
            _ => Err(spark_connect_core::error::SparkError::connect_msg(format!(
                "{estimator}.fit: server returned no model object reference"
            ))),
        }
    }

    pub(super) fn build_ml_relation(
        &self,
        df: &DataFrame,
        params: &Params,
    ) -> spark_connect_core::error::Result<proto::MlRelation> {
        with_transform_input(self.transform_relation(params)?, df)
    }

    /// The MlRelation of the transform by this model of `params`, of no input (see
    /// [`operator_transform`]).
    pub(super) fn transform_relation(
        &self,
        params: &Params,
    ) -> spark_connect_core::error::Result<proto::MlRelation> {
        operator_transform(
            proto::ml_relation::transform::Operator::ObjRef(self.0.model_ref.clone()),
            params,
        )
    }

    pub(super) fn transform(
        &self,
        df: &DataFrame,
        params: &Params,
    ) -> spark_connect_core::error::Result<DataFrame> {
        if df.session.session_id() != self.0.session.session_id() {
            return Err(spark_connect_core::error::SparkError::value_msg(
                "A fitted ML model must transform data from its fitting session",
            ));
        }
        let relation = proto::Relation {
            rel_type: Some(proto::relation::RelType::MlRelation(Box::new(
                self.transform_relation(params)?,
            ))),
            ..Default::default()
        };
        // The DataFrame keeps this model, and the plan of its input, alive.
        Ok(transform_of(
            df,
            relation,
            Some(RelationOwner(self.0.clone())),
        ))
    }
}

impl MlRef {
    /// The id of the object on the server.
    pub fn id(&self) -> &str {
        &self.0.model_ref.id
    }

    /// The session that holds the object.
    pub fn session(&self) -> &SparkSession {
        &self.0.session
    }

    /// The warning that the server sent with the object, the model of a fit, of a tree training
    /// that the memory control of its ML cache stopped early (see [`Model::fit_warning`](super::Model::fit_warning)). None of
    /// a fit without a warning, and of an object that a fetch or a read returns.
    pub fn fit_warning(&self) -> Option<&str> {
        self.0.fit_warning.as_deref()
    }

    /// An object that the server returned by its id (an `operator_info` of a fetch or a read), of
    /// which this client is the first owner.
    pub(crate) fn from_id(session: &SparkSession, id: &str) -> Self {
        Self(Arc::new(CachedModelRef {
            model_ref: proto::ObjectRef { id: id.to_string() },
            session: session.clone(),
            fit_warning: None,
            release: None,
            kept: Default::default(),
            released: Default::default(),
        }))
    }

    /// The object of the id `id` of the ML cache of `session`, which this client does not own, as
    /// the `RemoteModelRef` that a Python program gives a model's constructor
    /// (`LinearSVCModel(RemoteModelRef(id))`): its clones and the DataFrames whose plans read it
    /// share it, as of an object of this client, and the last of them to drop runs `release`
    /// rather than deleting it, which the owner of the object gives (the Python client releases a
    /// reference of the `RemoteModelRef`, as PySpark's model releases it when it is collected,
    /// which deletes the object at the last). `release` runs where the last owner drops, which
    /// can be a thread of the runtime. Not a stable API.
    #[doc(hidden)]
    pub fn of_reference(
        session: &SparkSession,
        id: &str,
        release: impl FnOnce() + Send + Sync + 'static,
    ) -> Self {
        Self(Arc::new(CachedModelRef {
            model_ref: proto::ObjectRef { id: id.to_string() },
            session: session.clone(),
            fit_warning: None,
            release: Some(Box::new(release)),
            kept: Default::default(),
            released: Default::default(),
        }))
    }

    /// Keep the object on the server when the last owner drops: neither delete it nor run the
    /// release of [`MlRef::of_reference`] (whose owner the drop of the release lets go of), as
    /// PySpark keeps the object of a model whose `_java_obj` is assigned another value, which its
    /// `__del__` releases instead. Not a stable API.
    #[doc(hidden)]
    pub fn keep(&self) {
        self.0.kept.store(true, std::sync::atomic::Ordering::SeqCst);
    }

    /// Whether this owner of the object is its only one, of no clone. Not a stable API.
    #[doc(hidden)]
    pub fn is_unshared(&self) -> bool {
        Arc::strong_count(&self.0) == 1
    }

    /// The number of the owners of the object: this one and its clones, of the values and the
    /// DataFrames that hold it. Not a stable API.
    #[doc(hidden)]
    pub fn owners(&self) -> usize {
        Arc::strong_count(&self.0)
    }

    /// Whether `other` is this object, of a clone of this owner (not another owner of the same
    /// id, of [`MlRef::of_reference`]). Not a stable API.
    #[doc(hidden)]
    pub fn is(&self, other: &MlRef) -> bool {
        Arc::ptr_eq(&self.0, &other.0)
    }

    /// Whether the object is this client's, which the drop of its last owner deletes: not one of
    /// [`MlRef::of_reference`], whose owner releases it. Not a stable API.
    #[doc(hidden)]
    pub fn is_owned(&self) -> bool {
        self.0.release.is_none()
    }

    /// Delete the object of this client ([`MlRef::is_owned`]) on the server now, as the drop of
    /// its last owner does, without waiting, while its owners live, as PySpark's `RemoteModelRef`
    /// deletes the object when the `__del__` of the last Python object that holds a reference of
    /// it releases it, whatever then uses the object, whose next requests fail on the server
    /// (`CONNECT_ML.CACHE_INVALID`). Once: the drop of its last owner then deletes nothing. Of an
    /// object that is kept ([`MlRef::keep`]), deleted before, or not this client's, nothing.
    /// Returns whether it deleted the object. Not a stable API.
    #[doc(hidden)]
    pub fn release(&self) -> bool {
        if !self.claim_release() {
            return false;
        }
        drop(
            self.0
                .session
                .release_ml_objects(vec![self.0.model_ref.clone()]),
        );
        true
    }

    /// Release an owned object and wait for its deletion, for Python finalizers that must
    /// finish before the next cache query. Call without the GIL and without a model borrow.
    /// Rust drops continue to use the nonblocking release path. Not a stable API.
    #[doc(hidden)]
    pub fn release_and_wait(&self) {
        if self.claim_release() {
            if let Some(task) = self
                .0
                .session
                .release_ml_objects(vec![self.0.model_ref.clone()])
            {
                let _ = spark_connect_core::runtime::block_on(task);
            }
        }
    }

    fn claim_release(&self) -> bool {
        use std::sync::atomic::Ordering;
        if !self.is_owned() || self.0.kept.load(Ordering::SeqCst) {
            return false;
        }
        if self.0.released.swap(true, Ordering::SeqCst) {
            return false;
        }
        true
    }

    pub(crate) fn object_ref(&self) -> proto::ObjectRef {
        self.0.model_ref.clone()
    }
}
