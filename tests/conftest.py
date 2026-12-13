#!/usr/bin/env python
# the pipeline scripts are named 01_... to 08_..., and a name that starts with
# a digit cannot be imported the usual way, so we load them by path

import importlib.util
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
SCRIPTS = os.path.join(REPO, "scripts")
sys.path.insert(0, SCRIPTS)

# pytest.ini keeps the temporary files of a test run under data/work, and
# pytest will not create the folders above it, so we do that here
os.makedirs(os.path.join(REPO, "data", "work"), exist_ok=True)


def load(script_name):
    path = os.path.join(SCRIPTS, script_name)
    mod_name = "pipeline_" + os.path.splitext(script_name)[0]
    spec = importlib.util.spec_from_file_location(mod_name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = mod
    spec.loader.exec_module(mod)
    return mod
