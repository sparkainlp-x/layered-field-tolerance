# SPDX-License-Identifier: AGPL-3.0-only
# Copyright (c) 2026 Jean-Francois Brisson (Spark AI NLP)
import subprocess,sys
for cmd in [[sys.executable,'audit.py'],[sys.executable,'deep/audit_deep.py'],[sys.executable,'-c','import test_layers; test_layers.test_bc(); test_layers.test_gate(); test_layers.test_order(); print("tests 3/3")']]:
    print(' '.join(cmd)); subprocess.check_call(cmd)
