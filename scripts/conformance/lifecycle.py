"""Run Workflow generation from Python, including delayed finalization."""

import ctypes as ffi
import gc
import os
from pathlib import Path
import sys
import weakref


def main(library: str) -> None:
    api = ffi.CDLL(str(Path(library).resolve()))
    pointer = ffi.c_void_p
    output = ffi.POINTER(pointer)
    api.nxrt_open_decoder.argtypes = [ffi.c_char_p, output]
    api.nxrt_generate_decoder.argtypes = [pointer, ffi.c_char_p, ffi.c_size_t, pointer, output]
    api.nxrt_generated_text_bytes.argtypes = [pointer, output, ffi.POINTER(ffi.c_size_t)]
    for call in (api.nxrt_open_decoder, api.nxrt_generate_decoder, api.nxrt_generated_text_bytes):
        call.restype = pointer
    api.nxrt_get_error_message.argtypes = [pointer]
    api.nxrt_get_error_message.restype = ffi.c_char_p
    for release in (api.nxrt_release_workflow_model, api.nxrt_release_generated_text, api.nxrt_release_status):
        release.argtypes = [pointer]
        release.restype = None

    def check(status):
        if status:
            try:
                raise RuntimeError(api.nxrt_get_error_message(status).decode("utf-8"))
            finally:
                api.nxrt_release_status(status)

    class Model:
        def __init__(self, path: Path):
            self.handle = pointer()
            check(api.nxrt_open_decoder(os.fsencode(path), ffi.byref(self.handle)))
            self.close = weakref.finalize(self, api.nxrt_release_workflow_model, self.handle)

    cases = [
        (Path("tests/fixtures/tiny-llm"), b"a", 2, None),
        (Path("mobile/native/generation.nxrtpackage"), b"user hello assistant", 4, "reply"),
        (Path("mobile/native/chat.nxrtpackage"), b"user hello hello assistant", 4, "reply reply"),
    ]
    for fixture, prompt, limit, expected, explicit in (
        (*case, close) for case in cases for close in (True, False)
    ):
        try:
            Model(fixture / "missing")
        except RuntimeError as error:
            assert error.args[0]
        else:
            raise AssertionError("missing model accepted")
        model = Model(fixture)
        result = pointer()
        try:
            check(api.nxrt_generate_decoder(model.handle, None, 1, None, ffi.byref(result)))
        except RuntimeError as error:
            assert error.args[0] and not result
        else:
            raise AssertionError("null prompt accepted")
        check(api.nxrt_generate_decoder(model.handle, prompt, limit, None, ffi.byref(result)))
        try:
            finalizer = model.close
            if explicit:
                finalizer()
            del model
            gc.collect()
            assert not finalizer.alive
            data, size = pointer(), ffi.c_size_t()
            check(api.nxrt_generated_text_bytes(result, ffi.byref(data), ffi.byref(size)))
            actual = ffi.string_at(data, size.value).decode("utf-8")
            assert actual and (expected is None or actual == expected), (fixture, actual)
        finally:
            api.nxrt_release_generated_text(result)


if __name__ == "__main__":
    main(sys.argv[1])
