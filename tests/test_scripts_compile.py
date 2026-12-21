"""모든 스크립트가 최소한 문법적으로 올바른지 (Kaggle 에서 실행하다 문법 오류로 멈추는 일 방지)."""
import glob
import py_compile

import pytest


@pytest.mark.parametrize("path", sorted(glob.glob("scripts/*.py") + glob.glob("nop/**/*.py", recursive=True)))
def test_compiles(path):
    py_compile.compile(path, doraise=True)
