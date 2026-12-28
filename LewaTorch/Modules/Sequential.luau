--!strict
--!optimize 2
--////////////////////////////////////////////////////////////////////
-- Modules.Sequential
--////////////////////////////////////////////////////////////////////

local Types = require(script.Parent.Parent.Types)
type Tensor = Types.Tensor
local ModuleBase = require(script.Parent.Module)
type Module = ModuleBase.Module

local Sequential = {}
Sequential.__index = Sequential
setmetatable(Sequential, {__index = ModuleBase})

export type Sequential = typeof(setmetatable({} :: {
    _ordered: {Module},
    _name: string,
    _parameters: {[string]: Tensor},
    _buffers: {[string]: Tensor},
    _modules: {[string]: Module},
    _training: boolean,
}, Sequential))

function Sequential.new(modules: {Module}): Sequential
    -- Task 174br: { userdata } used to be registered as a "module" and only failed later in parameters().
    if type(modules) ~= "table" then
        error("Sequential modules must be a table of Modules, got " .. type(modules), 2)
    end
    for i, m in ipairs(modules) do
        if type(m) ~= "table" or m.forward == nil then
            error("Sequential modules[" .. tostring(i) .. "] must be a Module, got " .. type(m), 2)
        end
    end
    local self: Sequential = setmetatable(ModuleBase.new("Sequential"), Sequential) :: Sequential
    self._ordered = {}
    for i, m in ipairs(modules) do
        local name = tostring(i)
        self:register_module(name, m)
        table.insert(self._ordered, m)
    end
    return self
end

function Sequential:forward(input: Tensor): Tensor
    local out: Tensor = input
    for _, m in ipairs(self._ordered) do
        out = m:forward(out)
    end
    return out
end

function Sequential:add_module(name: string, module: Module): Sequential
    self:register_module(name, module)
    table.insert(self._ordered, module)
    return self
end

Sequential.__call = ModuleBase.__call

return Sequential
