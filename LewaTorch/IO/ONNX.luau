--!strict
--!optimize 2
--////////////////////////////////////////////////////////////////////
-- IO.ONNX  Reserved leaf for ONNX interchange (graph emission).
-- Planned scope: model-proto building from captured graphs, opset-gated
-- lowering, then Import. Stubbed loudly until then.
--////////////////////////////////////////////////////////////////////
local Types = require(script.Parent.Parent.Types)

local ONNX = {}

export type ONNXExportConfig = {opset: number?}

function ONNX.Export(entries: {Types.IOEntry}, config: ONNXExportConfig?): string
    error("LewaTorch.IO.ONNX.Export is not implemented yet (config surface reserved: {opset})")
end

function ONNX.Import(blob: string): Types.IOImport
    error("LewaTorch.IO.ONNX.Import is not implemented yet")
end

return ONNX
