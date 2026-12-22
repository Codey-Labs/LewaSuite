local createEnum = require(script.Parent.Parent.Support.Enum)

-- Type parameter and generic declaration nodes:
--   Parameter -> (name: Type) in a function type, or a type function parameter
--   Type      -> T in <T>
--   Pack      -> T... in <T...>
--   Variadic  -> ...T in a type pack
return createEnum("TypeParams", {
	"Parameter",
	"Type",
	"Pack",
	"Variadic",
})
