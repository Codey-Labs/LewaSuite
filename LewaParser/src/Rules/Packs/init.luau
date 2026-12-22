-- Built-in rule packs. Custom packs can copy or extend these.
local Registry = require(script.Parent.Registry)
local ConditionalBindings = require(script.ConditionalBindings)

local Packs = {}

Packs.ConditionalBindings = Registry.normalizePack(ConditionalBindings)
Packs.builtin = table.freeze({ Packs.ConditionalBindings })

return table.freeze(Packs)
