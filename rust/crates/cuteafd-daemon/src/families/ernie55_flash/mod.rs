//! ERNIE 5.5 Flash target components. No serve registration until the complete
//! target attention inventory and shared scheduler backend are available.
#[allow(dead_code)]
pub(crate) mod cache;
#[allow(dead_code)]
pub(crate) mod experts;
#[allow(dead_code)]
pub(crate) mod draft;
#[allow(dead_code)]
pub(crate) mod draft_context;
#[allow(dead_code)]
pub(crate) mod deferred;
#[allow(dead_code)]
pub(crate) mod proposal;
#[allow(dead_code)]
pub(crate) mod programs;
#[allow(dead_code)]
pub(crate) mod projections;
#[allow(dead_code)]
pub(crate) mod forward;
#[allow(dead_code)]
pub(crate) mod block;
#[allow(dead_code)]
pub(crate) mod stage;
#[allow(dead_code)]
pub(crate) mod wave;
#[allow(dead_code)]
pub(crate) mod native;
#[allow(dead_code)]
pub(crate) mod graphs;
#[allow(dead_code)]
pub(crate) mod mla;
#[allow(dead_code)]
pub(crate) mod executor;
#[allow(dead_code)]
pub(crate) mod request;

// Hidden direct HTTP qualification only; no public family dispatch.
pub(crate) mod serve;

#[cfg(test)]
mod catalog_tests;
