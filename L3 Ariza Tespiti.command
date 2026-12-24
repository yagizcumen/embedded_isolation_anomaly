#!/bin/bash
# Çift tıkla: L3 Arıza Tespiti masaüstü uygulamasını açar.
cd "$(dirname "$0")"
exec .venv/bin/python sim/masaustu.py
