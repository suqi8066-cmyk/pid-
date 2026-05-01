#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""甲醇发电机组 ECU 分区域PID调速分析系统 - 入口"""

import sys
import os

# 确保模块路径正确
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from gui_app import main

if __name__ == "__main__":
    main()
