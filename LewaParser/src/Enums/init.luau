-- All fixed value sets in LewaParser. Every value is an opaque symbol.
local Enums = {}

Enums.Statements = require(script.Statements)
Enums.Expressions = require(script.Expressions)
Enums.Types = require(script.Types)
Enums.TableItems = require(script.TableItems)
Enums.TypeFields = require(script.TypeFields)
Enums.TypeParams = require(script.TypeParams)
Enums.StringParts = require(script.StringParts)
Enums.BinaryOps = require(script.BinaryOps)
Enums.UnaryOps = require(script.UnaryOps)
Enums.Issues = require(script.Issues)
Enums.Reasons = require(script.Reasons)
Enums.RequireKinds = require(script.RequireKinds)
Enums.Confidence = require(script.Confidence)
Enums.Severity = require(script.Severity)
Enums.VariableKinds = require(script.VariableKinds)
Enums.TypeAnnotationKinds = require(script.TypeAnnotationKinds)

return table.freeze(Enums)
