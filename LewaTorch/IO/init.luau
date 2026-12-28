--!strict
--!optimize 2
--////////////////////////////////////////////////////////////////////
-- IO  Model interchange formats (GGUF today, ONNX reserved).
-- Each leaf shares one call shape: Export(entries, config?) -> string,
-- Import(blob) -> {entries, metadata} where supported.
--////////////////////////////////////////////////////////////////////
local IO = {}
IO.GGUF = require(script.Parent.GGUF)
IO.ONNX = require(script.Parent.ONNX)
return IO
