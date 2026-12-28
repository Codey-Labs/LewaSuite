--!strict
--////////////////////////////////////////////////////////////////////
-- Parallel.Task
--////////////////////////////////////////////////////////////////////
local Types = require(script.Parent.Parent.Types)
type TaskDescriptor = Types.TaskDescriptor

local Task = {}

local _nextId = 0
function Task.New(kernelId: string, inputs: {Types.Tensor}, outputs: {Types.Tensor}, workRange: {number}, shape: {number}, strides: {{number}}, dtype: Types.DType, device: Types.Device, params: {[string]: number | string | boolean}?): TaskDescriptor
    _nextId += 1
    return {
        id = _nextId,
        kernelId = kernelId,
        inputs = inputs,
        outputs = outputs,
        workRange = workRange,
        shape = shape,
        strides = strides,
        dtype = dtype,
        device = device,
        params = params,
    }
end

return Task
