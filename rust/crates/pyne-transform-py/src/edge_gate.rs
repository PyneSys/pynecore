//! The native edge gate, called from the Python import hook (`native.edge_gate`).

use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList, PyTuple};

use crate::convert::FromPython;
use crate::unsupported;

/// The edge gate's findings of a module, as the Python ``gate_module`` answers them.
///
/// :param tree: The module as parsed; it is not changed.
/// :param source: The text the module was parsed from.
/// :return: A list of ``pine_type_table.Diag``, in report order.
/// :raises Unsupported: When the tree is no module the parser produced.
#[pyfunction]
pub fn edge_gate<'py>(
    py: Python<'py>,
    tree: &Bound<'py, PyAny>,
    source: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyList>> {
    // A text that is no valid UTF-8 (a lone surrogate) is the Python gate's to report
    let source: String =
        source.extract().map_err(|_| crate::Unsupported::new_err("a source that is no UTF-8"))?;
    // The gate asks of a string constant only that it is one
    let mut from = FromPython::new().lossy_strings();
    let root = from.node(tree)?;
    let diags =
        pyne_transform::edge_gate::gate_module(&from.ast, root, &source).map_err(unsupported)?;
    let table = py.import("pynecore.transformers.pine_type_table")?;
    let (diag_class, unknown_class) = (table.getattr("Diag")?, table.getattr("Unknown")?);
    let out = PyList::empty(py);
    for diag in diags {
        let origin = match &diag.origin {
            Some(origin) => {
                let kwargs = PyDict::new(py);
                kwargs.set_item("reason", &origin.reason)?;
                kwargs.set_item("line", origin.line)?;
                kwargs.set_item("col", origin.col)?;
                kwargs.set_item("detail", &origin.detail)?;
                unknown_class.call((), Some(&kwargs))?
            }
            None => py.None().into_bound(py),
        };
        let kwargs = PyDict::new(py);
        kwargs.set_item("message", &diag.message)?;
        kwargs.set_item("line", diag.line)?;
        kwargs.set_item("col", diag.col)?;
        kwargs.set_item("origin", origin)?;
        kwargs.set_item("fix", &diag.fix)?;
        kwargs.set_item("end_line", diag.end_line)?;
        kwargs.set_item("end_col", diag.end_col)?;
        kwargs.set_item("code", &diag.code)?;
        kwargs.set_item("args", PyTuple::new(py, &diag.args)?)?;
        out.append(diag_class.call((), Some(&kwargs))?)?;
    }
    Ok(out)
}

/// The names of the checks with a native port (``pyne_transform::CHECKS``).
#[pyfunction]
pub fn checks() -> Vec<&'static str> {
    pyne_transform::CHECKS.to_vec()
}
