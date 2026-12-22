local createEnum = require(script.Parent.Parent.Support.Enum)

-- Table type fields:
--   Property -> { name: Type }
--   Key      -> { [KeyType]: ValueType }
--   Value    -> { Type } (array entry)
return createEnum("TypeFields", {
	"Property",
	"Key",
	"Value",
})
