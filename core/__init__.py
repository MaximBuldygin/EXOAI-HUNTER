import sys, pathlib
_c=str(pathlib.Path(__file__).resolve().parent)
_r=str(pathlib.Path(__file__).resolve().parents[1])
for x in (_r,_c):
    if x not in sys.path: sys.path.insert(0,x)
