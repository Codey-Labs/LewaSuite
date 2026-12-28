--!strict
--////////////////////////////////////////////////////////////////////
-- Execution.Operation  semantic definition registry
--////////////////////////////////////////////////////////////////////
local Types = require(script.Parent.Parent.Types)
type OperationDefinition = Types.OperationDefinition
type Operation = Types.Operation
type ExecutionContext = Types.ExecutionContext
type OperationInputs = Types.OperationInputs
type Shape = Types.Shape
type DType = Types.DType
type Device = Types.Device

local Operation = {}

local registry: {[string]: OperationDefinition} = {}
local registrations: {string} = {}

function Operation.Register(def: OperationDefinition)
    assert(def.name ~= nil, "Operation need name")
    assert(registry[def.name] == nil, "duplicate operation registration: " .. tostring(def.name))
    registry[def.name] = def
    table.insert(registrations, def.name)
end

function Operation.RegisteredNames(): {string}
    return table.clone(registrations)
end

function Operation.Get(name: string): OperationDefinition?
    return registry[name]
end

function Operation.All(): {[string]: OperationDefinition}
    return registry
end

-- Task 235: the verification sweep must refuse to run against an empty or wrong Operation module
-- instead of printing "0 claims" and quietly proving nothing. Pure so a pin can feed an empty table.
function Operation.SweepGuard(entries: {[string]: Types.RuntimeValue}?, minimum: number?): (boolean, string)
    local n = 0
    if entries ~= nil then
        for _ in pairs(entries) do n += 1 end
    end
    local need = minimum or 50
    if n < need then
        return false, string.format("registry sweep: Operation.All() has %d entries, expected at least %d before sweeping (wrong Operation module?)", n, need)
    end
    return true, string.format("Operation.All() has %d entries", n)
end

function Operation.Create(name: string, differentiable: boolean, fusible: boolean): Operation
    return { name = name, differentiable = differentiable, fusible = fusible }
end

return Operation
