import builtins as _bi
_op=_bi.print
def _sp(*a,**k):
    try: _op(*a,**k)
    except Exception: pass
_bi.print=_sp
