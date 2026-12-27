import importlib

import jax
import pytest

import pdft


def test_version_string():
    assert isinstance(pdft.__version__, str)


def test_x64_enabled():
    import jax.numpy as jnp

    assert jnp.zeros(1, dtype=jnp.float64).dtype == jnp.float64


@pytest.mark.parametrize("configured", [True, False])
def test_importing_pdft_keeps_a_compile_cache_directory_that_is_configured(
    configured, tmp_path, monkeypatch
):
    """The default directory is for a process that has none: one set with
    ``jax.config.update`` before the import is not replaced."""
    monkeypatch.delenv("PDFT_DISABLE_COMPILE_CACHE", raising=False)
    monkeypatch.delenv("JAX_COMPILATION_CACHE_DIR", raising=False)
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "xdg"))
    mine = str(tmp_path / "mine")
    before = jax.config.jax_compilation_cache_dir
    try:
        jax.config.update("jax_compilation_cache_dir", mine if configured else None)
        importlib.reload(pdft)  # runs the package's import-time configuration again
        expected = mine if configured else str(tmp_path / "xdg" / "pdft" / "jax-compile-cache")
        assert jax.config.jax_compilation_cache_dir == expected
        assert (tmp_path / "xdg").exists() != configured
    finally:
        jax.config.update("jax_compilation_cache_dir", before)
