--!strict
--!optimize 2
-- LewaSchema: chainable, strongly typed validation for Luau, Lune, and Roblox.
--
--   local LewaSchema = require(path.to.LewaSchema)
--   local Person = LewaSchema.Object({ Name = LewaSchema.String():min(1) })
--   local result = Person:Validate({ Name = "Ada" })
local Core = require(script.Types.Core)
local Tables = require(script.Types.Tables)
local Roblox = require(script.Types.Roblox)
local Enums = require(script.Types.Enums)

local LewaSchema = {
	Version = "1.0.0",
	Enums = Enums,

	-- Core and Luau types
	String = Core.String,
	Number = Core.Number,
	Integer = Core.Integer,
	Boolean = Core.Boolean,
	Any = Core.Any,
	Nil = Core.Nil,
	Func = Core.Func,
	Thread = Core.Thread,
	Literal = Core.Literal,
	Choice = Core.Choice,
	Buffer = Core.Buffer,
	DataType = Core.DataType,

	-- Table types
	Object = Tables.Object,
	Array = Tables.Array,
	Tuple = Tables.Tuple,
	Dictionary = Tables.Dictionary,
	Union = Tables.Union,
	Intersection = Tables.Intersection,
	Lazy = Tables.Lazy,

	-- Roblox types with special methods
	Instance = Roblox.Instance,
	EnumItem = Roblox.EnumItem,
	Vector2 = Roblox.Vector2,
	Vector3 = Roblox.Vector3,
	DateTime = Roblox.DateTime,
	NumberRange = Roblox.NumberRange,
	NumberSequence = Roblox.NumberSequence,
	TweenInfo = Roblox.TweenInfo,
	CFrame = Roblox.CFrame,
	Color3 = Roblox.Color3,
	UDim = Roblox.UDim,
	UDim2 = Roblox.UDim2,
	BrickColor = Roblox.BrickColor,

	-- Roblox type checks only
	Ray = Roblox.Ray,
	Rect = Roblox.Rect,
	Region3 = Roblox.Region3,
	Region3int16 = Roblox.Region3int16,
	Vector2int16 = Roblox.Vector2int16,
	Vector3int16 = Roblox.Vector3int16,
	PathWaypoint = Roblox.PathWaypoint,
	Path2DControlPoint = Roblox.Path2DControlPoint,
	ColorSequence = Roblox.ColorSequence,
	ColorSequenceKeypoint = Roblox.ColorSequenceKeypoint,
	Font = Roblox.Font,
	PhysicalProperties = Roblox.PhysicalProperties,
	Axes = Roblox.Axes,
	Faces = Roblox.Faces,
	NumberSequenceKeypoint = Roblox.NumberSequenceKeypoint,
	FloatCurveKey = Roblox.FloatCurveKey,
	RotationCurveKey = Roblox.RotationCurveKey,
	ValueCurveKey = Roblox.ValueCurveKey,
	Random = Roblox.Random,
	OverlapParams = Roblox.OverlapParams,
	RaycastParams = Roblox.RaycastParams,
	RaycastResult = Roblox.RaycastResult,
	RBXScriptSignal = Roblox.RBXScriptSignal,
	RBXScriptConnection = Roblox.RBXScriptConnection,
	AdReward = Roblox.AdReward,
	CatalogSearchParams = Roblox.CatalogSearchParams,
	Collection = Roblox.Collection,
	Content = Roblox.Content,
	DockWidgetPluginGuiInfo = Roblox.DockWidgetPluginGuiInfo,
	Enum = Roblox.Enum,
	InstanceHandle = Roblox.InstanceHandle,
	Secret = Roblox.Secret,
	SecurityCapabilities = Roblox.SecurityCapabilities,
	SharedTable = Roblox.SharedTable,
	User = Roblox.User,
}

table.freeze(LewaSchema)
return LewaSchema
