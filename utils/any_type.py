"""Wildcard sockets for ComfyUI versions that compare socket types with !=."""


class AnyType(str):
    def __ne__(self, other):
        return False


any_typ = AnyType("*")
