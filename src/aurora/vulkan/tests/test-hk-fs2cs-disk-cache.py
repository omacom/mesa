# SPDX-License-Identifier: MIT
"""Exercise cold and warm FS2CS lookups in separate processes."""

import os
import subprocess
import sys
import tempfile


def run(backend):
    with tempfile.TemporaryDirectory() as directory:
        env = dict(os.environ, MESA_SHADER_CACHE_DIR=directory,
                   MESA_SHADER_CACHE_DISABLE="false",
                   MESA_DISK_CACHE_COMBINE_RW_WITH_RO_FOZ="false")
        for mode in ("MULTI_FILE", "SINGLE_FILE", "DATABASE"):
            env["MESA_DISK_CACHE_" + mode] = str(mode == backend).lower()

        for case in ("cold", "warm"):
            subprocess.run([sys.argv[1], case], env=env, check=True)
        if backend == "MULTI_FILE":
            subprocess.run([sys.argv[1], "controls"], env=env, check=True)
            env["MESA_SHADER_CACHE_DISABLE"] = "true"
            subprocess.run([sys.argv[1], "disabled"], env=env, check=True)


if __name__ == "__main__":
    for backend in ("MULTI_FILE", "SINGLE_FILE", "DATABASE"):
        run(backend)
