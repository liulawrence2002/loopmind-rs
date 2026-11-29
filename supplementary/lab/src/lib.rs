//! Starter code for weight-editing ("alignment") algorithms and gradient-free training
//! modes on a LoopMind checkpoint. See this crate's README.
//!
//! - [`workbench`]: one checkpoint, its test items, and every measurement.
//! - [`algorithm`]: the [`Algorithm`] trait, the runner, and the registry.
//! - [`edits`]: algorithms that use the gradient.
//! - [`gradient_free`]: algorithms that only score the model forward.
//! - [`task_vector`]: saving an edit as a vector and combining vectors.
//! - [`guided`]: steering at decoding time, with no weight change.
//! - [`tensors`]: arithmetic on weight lists.

pub mod algorithm;
pub mod edits;
pub mod gradient_free;
pub mod guided;
pub mod task_vector;
pub mod tensors;
pub mod workbench;

pub use algorithm::{build, report, report_markdown, run, Algorithm, Knobs, CATALOG};
pub use workbench::{BenchOptions, Workbench};
