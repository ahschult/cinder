//! Internal numeric primitives — `pub(crate)` only.
//!
//! This module depends on nothing but `std` and `crate::error`.
//! Every algorithm in cinder pulls from here rather than reimplementing.

pub(crate) mod linalg;
pub(crate) mod moments;
pub(crate) mod optimize;
pub(crate) mod special;
