#!/usr/bin/env python
# python will not import 00_ as a module
# so these are loaded by path

import importlib.util
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
SCRIPTS = os.path.join(REPO, "scripts")
sys.path.insert(0, SCRIPTS)

# pytest will not create its basetemp's parents
os.makedirs(os.path.join(REPO, "data", "work"), exist_ok=True)


def load(script_name):
    path = os.path.join(SCRIPTS, script_name)
    mod_name = "pipeline_" + os.path.splitext(script_name)[0]
    spec = importlib.util.spec_from_file_location(mod_name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = mod
    spec.loader.exec_module(mod)
    return mod
