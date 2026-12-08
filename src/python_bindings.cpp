#define PY_SSIZE_T_CLEAN
#include <Python.h>

#include "vectorflow/cuda_ops.hpp"
#include "vectorflow/matrix.hpp"
#include "vectorflow/model.hpp"

#include <cstring>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

struct PyObjDeleter {
    void operator()(PyObject* obj) const { Py_XDECREF(obj); }
};
using UniquePyObj = std::unique_ptr<PyObject, PyObjDeleter>;

bool read_buffer_scalar(const char* ptr, char format, double& out) {
    switch (format) {
        case 'f': {
            float v = 0.0f;
            std::memcpy(&v, ptr, sizeof(float));
            out = static_cast<double>(v);
            return true;
        }
        case 'd': {
            double v = 0.0;
            std::memcpy(&v, ptr, sizeof(double));
            out = v;
            return true;
        }
        case 'i': {
            int v = 0;
            std::memcpy(&v, ptr, sizeof(int));
            out = static_cast<double>(v);
            return true;
        }
        case 'l': {
            long v = 0;
            std::memcpy(&v, ptr, sizeof(long));
            out = static_cast<double>(v);
            return true;
        }
        case 'q': {
            long long v = 0;
            std::memcpy(&v, ptr, sizeof(long long));
            out = static_cast<double>(v);
            return true;
        }
        default:
            return false;
    }
}

bool py_to_matrix(PyObject* obj, vectorflow::Matrix& out) {
    if (PyObject_CheckBuffer(obj)) {
        Py_buffer view;
        if (PyObject_GetBuffer(obj, &view, PyBUF_STRIDES | PyBUF_FORMAT) == 0) {
            struct BufferGuard {
                Py_buffer* v;
                ~BufferGuard() { PyBuffer_Release(v); }
            } guard{&view};

            if (view.ndim == 2 && view.format != nullptr && view.format[0] != '\0' && view.format[1] == '\0') {
                Py_ssize_t rows = view.shape[0];
                Py_ssize_t cols = view.shape[1];
                if (rows <= 0 || cols <= 0) {
                    PyErr_SetString(PyExc_ValueError, "Matrix cannot be empty.");
                    return false;
                }
                char fmt = view.format[0];
                std::vector<float> values;
                values.reserve(static_cast<std::size_t>(rows) * static_cast<std::size_t>(cols));
                for (Py_ssize_t r = 0; r < rows; ++r) {
                    for (Py_ssize_t c = 0; c < cols; ++c) {
                        Py_ssize_t indices[2] = {r, c};
                        char* elem = static_cast<char*>(PyBuffer_GetPointer(&view, indices));
                        double val = 0.0;
                        if (!read_buffer_scalar(elem, fmt, val)) {
                            PyErr_SetString(PyExc_TypeError, "Unsupported buffer element dtype; expected float32/float64/int.");
                            return false;
                        }
                        values.push_back(static_cast<float>(val));
                    }
                }
                out = vectorflow::Matrix(
                    static_cast<std::size_t>(rows),
                    static_cast<std::size_t>(cols),
                    std::move(values)
                );
                return true;
            }
        } else {
            PyErr_Clear();
        }
    }

    if (PyUnicode_Check(obj) || PyBytes_Check(obj)) {
        PyErr_SetString(PyExc_TypeError, "Expected a 2D sequence of numbers, not a string/bytes.");
        return false;
    }

    UniquePyObj seq(PySequence_Fast(obj, "Expected a 2D sequence of numbers."));
    if (!seq) {
        return false;
    }

    Py_ssize_t rows = PySequence_Fast_GET_SIZE(seq.get());
    if (rows == 0) {
        PyErr_SetString(PyExc_ValueError, "Matrix cannot be empty.");
        return false;
    }

    PyObject** row_items = PySequence_Fast_ITEMS(seq.get());
    Py_ssize_t cols = -1;
    std::vector<float> flat;

    for (Py_ssize_t r = 0; r < rows; ++r) {
        PyObject* row_obj = row_items[r];
        if (PyUnicode_Check(row_obj) || PyBytes_Check(row_obj)) {
            PyErr_SetString(PyExc_TypeError, "Expected a 2D sequence of numbers.");
            return false;
        }
        UniquePyObj row_seq(PySequence_Fast(row_obj, "Each row in a 2D matrix must be a sequence."));
        if (!row_seq) {
            return false;
        }
        Py_ssize_t row_len = PySequence_Fast_GET_SIZE(row_seq.get());
        if (row_len == 0) {
            PyErr_SetString(PyExc_ValueError, "Matrix rows cannot be empty.");
            return false;
        }
        if (cols < 0) {
            cols = row_len;
            flat.reserve(static_cast<std::size_t>(rows) * static_cast<std::size_t>(cols));
        } else if (row_len != cols) {
            PyErr_SetString(PyExc_ValueError, "All rows in a matrix must have the same length.");
            return false;
        }

        PyObject** elem_items = PySequence_Fast_ITEMS(row_seq.get());
        for (Py_ssize_t c = 0; c < cols; ++c) {
            double val = PyFloat_AsDouble(elem_items[c]);
            if (val == -1.0 && PyErr_Occurred()) {
                return false;
            }
            flat.push_back(static_cast<float>(val));
        }
    }

    out = vectorflow::Matrix(
        static_cast<std::size_t>(rows),
        static_cast<std::size_t>(cols),
        std::move(flat)
    );
    return true;
}

bool py_to_vector(PyObject* obj, std::vector<float>& out) {
    if (PyUnicode_Check(obj) || PyBytes_Check(obj)) {
        PyErr_SetString(PyExc_TypeError, "Expected a 1D sequence of numbers.");
        return false;
    }
    UniquePyObj seq(PySequence_Fast(obj, "Expected a 1D sequence of numbers."));
    if (!seq) {
        return false;
    }
    Py_ssize_t n = PySequence_Fast_GET_SIZE(seq.get());
    if (n == 0) {
        PyErr_SetString(PyExc_ValueError, "Input vector cannot be empty.");
        return false;
    }
    out.resize(static_cast<std::size_t>(n));
    PyObject** items = PySequence_Fast_ITEMS(seq.get());
    for (Py_ssize_t i = 0; i < n; ++i) {
        double val = PyFloat_AsDouble(items[i]);
        if (val == -1.0 && PyErr_Occurred()) {
            return false;
        }
        out[static_cast<std::size_t>(i)] = static_cast<float>(val);
    }
    return true;
}

bool is_1d_sequence(PyObject* obj) {
    if (PyObject_CheckBuffer(obj)) {
        Py_buffer view;
        if (PyObject_GetBuffer(obj, &view, PyBUF_SIMPLE) == 0) {
            int ndim = view.ndim;
            PyBuffer_Release(&view);
            return ndim == 1;
        }
        PyErr_Clear();
    }
    if (!PySequence_Check(obj) || PyUnicode_Check(obj) || PyBytes_Check(obj)) {
        return false;
    }
    UniquePyObj seq(PySequence_Fast(obj, "Expected sequence."));
    if (!seq) {
        PyErr_Clear();
        return false;
    }
    if (PySequence_Fast_GET_SIZE(seq.get()) == 0) {
        return false;
    }
    PyObject* first = PySequence_Fast_GET_ITEM(seq.get(), 0);
    return PyNumber_Check(first) != 0;
}

PyObject* vector_to_py(const std::vector<float>& vec) {
    PyObject* list = PyList_New(static_cast<Py_ssize_t>(vec.size()));
    if (!list) return nullptr;
    for (std::size_t i = 0; i < vec.size(); ++i) {
        PyObject* num = PyFloat_FromDouble(static_cast<double>(vec[i]));
        if (!num) {
            Py_DECREF(list);
            return nullptr;
        }
        PyList_SET_ITEM(list, static_cast<Py_ssize_t>(i), num);
    }
    return list;
}

PyObject* matrix_to_py(const vectorflow::Matrix& m) {
    PyObject* outer = PyList_New(static_cast<Py_ssize_t>(m.rows));
    if (!outer) return nullptr;

    for (std::size_t r = 0; r < m.rows; ++r) {
        PyObject* row = PyList_New(static_cast<Py_ssize_t>(m.cols));
        if (!row) {
            Py_DECREF(outer);
            return nullptr;
        }
        for (std::size_t c = 0; c < m.cols; ++c) {
            PyObject* num = PyFloat_FromDouble(static_cast<double>(m.at(r, c)));
            if (!num) {
                Py_DECREF(row);
                Py_DECREF(outer);
                return nullptr;
            }
            PyList_SET_ITEM(row, static_cast<Py_ssize_t>(c), num);
        }
        PyList_SET_ITEM(outer, static_cast<Py_ssize_t>(r), row);
    }
    return outer;
}

PyObject* translate_cpp_exception(const std::exception& e, bool is_value_err) {
    PyErr_SetString(is_value_err ? PyExc_ValueError : PyExc_RuntimeError, e.what());
    return nullptr;
}

// --- Module-level functions ---

PyObject* py_has_cuda(PyObject* /*self*/, PyObject* /*args*/) {
    if (vectorflow::cuda_available()) {
        Py_RETURN_TRUE;
    }
    Py_RETURN_FALSE;
}

using BinaryMatrixOp = vectorflow::Matrix (*)(const vectorflow::Matrix&, const vectorflow::Matrix&, bool);

PyObject* run_binary_op(PyObject* args, PyObject* kwargs, BinaryMatrixOp op) {
    static const char* kwlist[] = {"a", "b", "use_cuda", nullptr};
    PyObject* a_obj = nullptr;
    PyObject* b_obj = nullptr;
    int use_cuda = 1;
    if (!PyArg_ParseTupleAndKeywords(args, kwargs, "OO|p", const_cast<char**>(kwlist), &a_obj, &b_obj, &use_cuda)) {
        return nullptr;
    }

    vectorflow::Matrix a, b;
    if (!py_to_matrix(a_obj, a) || !py_to_matrix(b_obj, b)) {
        return nullptr;
    }

    try {
        vectorflow::Matrix res = op(a, b, use_cuda != 0);
        return matrix_to_py(res);
    } catch (const std::invalid_argument& e) {
        return translate_cpp_exception(e, true);
    } catch (const std::exception& e) {
        return translate_cpp_exception(e, false);
    }
}

PyObject* py_add(PyObject* /*self*/, PyObject* args, PyObject* kwargs) {
    return run_binary_op(args, kwargs, vectorflow::add);
}

PyObject* py_subtract(PyObject* /*self*/, PyObject* args, PyObject* kwargs) {
    return run_binary_op(args, kwargs, vectorflow::subtract);
}

PyObject* py_multiply(PyObject* /*self*/, PyObject* args, PyObject* kwargs) {
    return run_binary_op(args, kwargs, vectorflow::multiply);
}

PyObject* py_transpose(PyObject* /*self*/, PyObject* args, PyObject* kwargs) {
    static const char* kwlist[] = {"a", "use_cuda", nullptr};
    PyObject* a_obj = nullptr;
    int use_cuda = 1;
    if (!PyArg_ParseTupleAndKeywords(args, kwargs, "O|p", const_cast<char**>(kwlist), &a_obj, &use_cuda)) {
        return nullptr;
    }

    vectorflow::Matrix a;
    if (!py_to_matrix(a_obj, a)) {
        return nullptr;
    }

    try {
        vectorflow::Matrix res = vectorflow::transpose(a, use_cuda != 0);
        return matrix_to_py(res);
    } catch (const std::invalid_argument& e) {
        return translate_cpp_exception(e, true);
    } catch (const std::exception& e) {
        return translate_cpp_exception(e, false);
    }
}

// --- Model Python Type ---

struct PyModel {
    PyObject_HEAD
    vectorflow::Model* cpp_model;
};

void PyModel_dealloc(PyModel* self) {
    delete self->cpp_model;
    self->cpp_model = nullptr;
    Py_TYPE(self)->tp_free(reinterpret_cast<PyObject*>(self));
}

PyObject* PyModel_new(PyTypeObject* type, PyObject* /*args*/, PyObject* /*kwargs*/) {
    PyModel* self = reinterpret_cast<PyModel*>(type->tp_alloc(type, 0));
    if (self != nullptr) {
        self->cpp_model = nullptr;
    }
    return reinterpret_cast<PyObject*>(self);
}

int PyModel_init(PyModel* self, PyObject* args, PyObject* kwargs) {
    static const char* kwlist[] = {"layers", "activation", "use_cuda", "seed", nullptr};
    PyObject* layers_obj = nullptr;
    const char* act_str = "sigmoid";
    int use_cuda = 1;
    unsigned int seed = 0;

    if (!PyArg_ParseTupleAndKeywords(
            args, kwargs, "O|spI", const_cast<char**>(kwlist),
            &layers_obj, &act_str, &use_cuda, &seed)) {
        return -1;
    }

    if (PyUnicode_Check(layers_obj) || PyBytes_Check(layers_obj)) {
        PyErr_SetString(PyExc_TypeError, "layers must be a sequence of positive integers.");
        return -1;
    }
    UniquePyObj seq(PySequence_Fast(layers_obj, "layers must be a sequence of positive integers."));
    if (!seq) {
        return -1;
    }
    Py_ssize_t n = PySequence_Fast_GET_SIZE(seq.get());
    std::vector<int> layers;
    layers.reserve(static_cast<std::size_t>(n));
    PyObject** items = PySequence_Fast_ITEMS(seq.get());
    for (Py_ssize_t i = 0; i < n; ++i) {
        long v = PyLong_AsLong(items[i]);
        if (v == -1 && PyErr_Occurred()) {
            return -1;
        }
        layers.push_back(static_cast<int>(v));
    }

    try {
        vectorflow::Activation act = vectorflow::parse_activation(act_str);
        auto* created = new vectorflow::Model(std::move(layers), act, use_cuda != 0, seed);
        delete self->cpp_model;
        self->cpp_model = created;
    } catch (const std::invalid_argument& e) {
        PyErr_SetString(PyExc_ValueError, e.what());
        return -1;
    } catch (const std::exception& e) {
        PyErr_SetString(PyExc_RuntimeError, e.what());
        return -1;
    }
    return 0;
}

PyObject* PyModel_train(PyModel* self, PyObject* args, PyObject* kwargs) {
    static const char* kwlist[] = {"x", "y", "epochs", "learning_rate", "verbose", nullptr};
    PyObject* x_obj = nullptr;
    PyObject* y_obj = nullptr;
    int epochs = 100;
    float learning_rate = 0.05f;
    int verbose = 0;

    if (!PyArg_ParseTupleAndKeywords(
            args, kwargs, "OO|ifp", const_cast<char**>(kwlist),
            &x_obj, &y_obj, &epochs, &learning_rate, &verbose)) {
        return nullptr;
    }

    vectorflow::Matrix x, y;
    if (!py_to_matrix(x_obj, x) || !py_to_matrix(y_obj, y)) {
        return nullptr;
    }

    try {
        std::vector<float> losses = self->cpp_model->train(x, y, epochs, learning_rate, verbose != 0);
        return vector_to_py(losses);
    } catch (const std::invalid_argument& e) {
        return translate_cpp_exception(e, true);
    } catch (const std::exception& e) {
        return translate_cpp_exception(e, false);
    }
}

PyObject* PyModel_predict(PyModel* self, PyObject* args, PyObject* kwargs) {
    static const char* kwlist[] = {"x", nullptr};
    PyObject* x_obj = nullptr;
    if (!PyArg_ParseTupleAndKeywords(args, kwargs, "O", const_cast<char**>(kwlist), &x_obj)) {
        return nullptr;
    }

    try {
        if (is_1d_sequence(x_obj)) {
            std::vector<float> vec;
            if (!py_to_vector(x_obj, vec)) {
                return nullptr;
            }
            return vector_to_py(self->cpp_model->predict_one(vec));
        }

        vectorflow::Matrix x;
        if (!py_to_matrix(x_obj, x)) {
            return nullptr;
        }
        return matrix_to_py(self->cpp_model->predict(x));
    } catch (const std::invalid_argument& e) {
        return translate_cpp_exception(e, true);
    } catch (const std::exception& e) {
        return translate_cpp_exception(e, false);
    }
}

PyObject* PyModel_get_layers(PyModel* self, void* /*closure*/) {
    const auto& layers = self->cpp_model->layers();
    PyObject* list = PyList_New(static_cast<Py_ssize_t>(layers.size()));
    if (!list) return nullptr;
    for (std::size_t i = 0; i < layers.size(); ++i) {
        PyObject* item = PyLong_FromLong(layers[i]);
        if (!item) {
            Py_DECREF(list);
            return nullptr;
        }
        PyList_SET_ITEM(list, static_cast<Py_ssize_t>(i), item);
    }
    return list;
}

PyObject* PyModel_get_activation(PyModel* self, void* /*closure*/) {
    std::string name = vectorflow::activation_name(self->cpp_model->activation());
    return PyUnicode_FromString(name.c_str());
}

PyObject* PyModel_get_use_cuda(PyModel* self, void* /*closure*/) {
    if (self->cpp_model->use_cuda()) {
        Py_RETURN_TRUE;
    }
    Py_RETURN_FALSE;
}

PyMethodDef PyModel_methods[] = {
    {"train", reinterpret_cast<PyCFunction>(reinterpret_cast<void (*)()>(PyModel_train)),
     METH_VARARGS | METH_KEYWORDS,
     "Train the neural network and return per-epoch MSE losses."},
    {"predict", reinterpret_cast<PyCFunction>(reinterpret_cast<void (*)()>(PyModel_predict)),
     METH_VARARGS | METH_KEYWORDS,
     "Run forward inference on a 1D sample or 2D batch."},
    {nullptr, nullptr, 0, nullptr}
};

PyGetSetDef PyModel_getset[] = {
    {"layers", reinterpret_cast<getter>(PyModel_get_layers), nullptr, "Layer sizes", nullptr},
    {"activation", reinterpret_cast<getter>(PyModel_get_activation), nullptr, "Activation function name", nullptr},
    {"use_cuda", reinterpret_cast<getter>(PyModel_get_use_cuda), nullptr, "Whether CUDA is enabled for this model", nullptr},
    {nullptr, nullptr, nullptr, nullptr, nullptr}
};

PyTypeObject PyModelType = {
    PyVarObject_HEAD_INIT(nullptr, 0)
    "vectorflow._core.Model",          // tp_name
    sizeof(PyModel),                   // tp_basicsize
    0,                                 // tp_itemsize
    reinterpret_cast<destructor>(PyModel_dealloc),  // tp_dealloc
    0,                                 // tp_vectorcall_offset
    nullptr,                           // tp_getattr
    nullptr,                           // tp_setattr
    nullptr,                           // tp_as_async
    nullptr,                           // tp_repr
    nullptr,                           // tp_as_number
    nullptr,                           // tp_as_sequence
    nullptr,                           // tp_as_mapping
    nullptr,                           // tp_hash
    nullptr,                           // tp_call
    nullptr,                           // tp_str
    nullptr,                           // tp_getattro
    nullptr,                           // tp_setattro
    nullptr,                           // tp_as_buffer
    Py_TPFLAGS_DEFAULT,                // tp_flags
    "Multilayer perceptron neural network accelerated with C++/CUDA.",  // tp_doc
    nullptr,                           // tp_traverse
    nullptr,                           // tp_clear
    nullptr,                           // tp_richcompare
    0,                                 // tp_weaklistoffset
    nullptr,                           // tp_iter
    nullptr,                           // tp_iternext
    PyModel_methods,                   // tp_methods
    nullptr,                           // tp_members
    PyModel_getset,                    // tp_getset
    nullptr,                           // tp_base
    nullptr,                           // tp_dict
    nullptr,                           // tp_descr_get
    nullptr,                           // tp_descr_set
    0,                                 // tp_dictoffset
    reinterpret_cast<initproc>(PyModel_init),  // tp_init
    nullptr,                           // tp_alloc
    PyModel_new,                       // tp_new
    nullptr,                           // tp_free
    nullptr,                           // tp_is_gc
    nullptr,                           // tp_bases
    nullptr,                           // tp_mro
    nullptr,                           // tp_cache
    nullptr,                           // tp_subclasses
    nullptr,                           // tp_weaklist
    nullptr,                           // tp_del
    0,                                 // tp_version_tag
    nullptr,                           // tp_finalize
    nullptr,                           // tp_vectorcall
    0                                  // tp_watched
};

PyMethodDef module_methods[] = {
    {"has_cuda", py_has_cuda, METH_NOARGS, "Return True if compiled with CUDA and a CUDA device is available."},
    {"add", reinterpret_cast<PyCFunction>(reinterpret_cast<void (*)()>(py_add)), METH_VARARGS | METH_KEYWORDS, "Add two 2D matrices."},
    {"subtract", reinterpret_cast<PyCFunction>(reinterpret_cast<void (*)()>(py_subtract)), METH_VARARGS | METH_KEYWORDS, "Subtract two 2D matrices."},
    {"multiply", reinterpret_cast<PyCFunction>(reinterpret_cast<void (*)()>(py_multiply)), METH_VARARGS | METH_KEYWORDS, "Multiply two 2D matrices."},
    {"transpose", reinterpret_cast<PyCFunction>(reinterpret_cast<void (*)()>(py_transpose)), METH_VARARGS | METH_KEYWORDS, "Transpose a 2D matrix."},
    {nullptr, nullptr, 0, nullptr}
};

PyModuleDef vectorflow_module = {
    PyModuleDef_HEAD_INIT,
    "_core",
    "VectorFlow C++/CUDA accelerated matrix and neural network backend.",
    -1,
    module_methods,
    nullptr,
    nullptr,
    nullptr,
    nullptr
};

}  // namespace

PyMODINIT_FUNC PyInit__core(void) {
    if (PyType_Ready(&PyModelType) < 0) {
        return nullptr;
    }

    PyObject* module = PyModule_Create(&vectorflow_module);
    if (!module) {
        return nullptr;
    }

    Py_INCREF(&PyModelType);
    if (PyModule_AddObject(module, "Model", reinterpret_cast<PyObject*>(&PyModelType)) < 0) {
        Py_DECREF(&PyModelType);
        Py_DECREF(module);
        return nullptr;
    }

    return module;
}
