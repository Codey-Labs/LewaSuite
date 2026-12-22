local createEnum = require(script.Parent.Parent.Support.Enum)

-- Exact   -> the target file is known.
-- Unknown -> the target file is not known.
return createEnum("Confidence", {
	"Exact",
	"Unknown",
})
