--!strict
--!optimize 2
-- Roblox data type schema constructors. Every named schema checks
-- typeof(value) == name. Loading this module does not touch Roblox globals;
-- only calling a Roblox schema in Studio does.
local Schema = require(script.Parent.Parent.Support.Schema)
local Types = require(script.Parent.Shared)

local Roblox = {}

local type = type
local typeof = typeof
local error = error
local tableFreeze = table.freeze

--- Accepts any Instance. With className, also requires IsA(className).
function Roblox.Instance(className: string?): Schema.Schema
	if className ~= nil and type(className) ~= "string" then
		error("LewaSchema: Instance className must be a string.", 2)
	end
	local isAList: { string } = {}
	if className ~= nil then
		isAList[1] = className
	end
	return Schema.fromSpec({
		Kind = "Instance",
		Nullable = false,
		IsAList = isAList,
	})
end

--- Accepts any EnumItem. With enumType, requires that exact Enum.
function Roblox.EnumItem(enumType: Types.Value?): Schema.Schema
	if enumType ~= nil and typeof(enumType) ~= "Enum" then
		error("LewaSchema: EnumItem needs an Enum, for example Enum.Material.", 2)
	end
	return Schema.fromSpec({
		Kind = "EnumItem",
		Nullable = false,
		EnumType = enumType,
	})
end

--- Accepts a Vector2. Supports min, max, magnitude, and coerce.
function Roblox.Vector2(): Schema.Schema
	return Schema.new("Vector2")
end

--- Accepts a Vector3. Supports min, max, magnitude, and coerce.
function Roblox.Vector3(): Schema.Schema
	return Schema.new("Vector3")
end

--- Accepts a DateTime. Supports min, max, and coerce from Unix seconds or ISO 8601.
function Roblox.DateTime(): Schema.Schema
	return Schema.new("DateTime")
end

--- Accepts a NumberRange. Supports min on Min and max on Max.
function Roblox.NumberRange(): Schema.Schema
	return Schema.new("NumberRange")
end

--- Accepts a NumberSequence. Supports min and max on every keypoint Value.
function Roblox.NumberSequence(): Schema.Schema
	return Schema.new("NumberSequence")
end

--- Accepts a TweenInfo. Supports time(min, max?).
function Roblox.TweenInfo(): Schema.Schema
	return Schema.new("TweenInfo")
end

local function typeOnly(name: string): () -> Schema.Schema
	return function(): Schema.Schema
		return Schema.fromSpec({
			Kind = "TypeName",
			Nullable = false,
			TypeName = name,
		})
	end
end

-- Special-method types with only type checks.
--- Accepts a CFrame.
Roblox.CFrame = typeOnly("CFrame")
--- Accepts a Color3.
Roblox.Color3 = typeOnly("Color3")
--- Accepts a UDim.
Roblox.UDim = typeOnly("UDim")
--- Accepts a UDim2.
Roblox.UDim2 = typeOnly("UDim2")
--- Accepts a BrickColor.
Roblox.BrickColor = typeOnly("BrickColor")

-- Space and shapes.
--- Accepts a Ray.
Roblox.Ray = typeOnly("Ray")
--- Accepts a Rect.
Roblox.Rect = typeOnly("Rect")
--- Accepts a Region3.
Roblox.Region3 = typeOnly("Region3")
--- Accepts a Region3int16.
Roblox.Region3int16 = typeOnly("Region3int16")
--- Accepts a Vector2int16.
Roblox.Vector2int16 = typeOnly("Vector2int16")
--- Accepts a Vector3int16.
Roblox.Vector3int16 = typeOnly("Vector3int16")
--- Accepts a PathWaypoint.
Roblox.PathWaypoint = typeOnly("PathWaypoint")
--- Accepts a Path2DControlPoint.
Roblox.Path2DControlPoint = typeOnly("Path2DControlPoint")

-- Appearance, surfaces, and physics.
--- Accepts a ColorSequence.
Roblox.ColorSequence = typeOnly("ColorSequence")
--- Accepts a ColorSequenceKeypoint.
Roblox.ColorSequenceKeypoint = typeOnly("ColorSequenceKeypoint")
--- Accepts a Font.
Roblox.Font = typeOnly("Font")
--- Accepts a PhysicalProperties.
Roblox.PhysicalProperties = typeOnly("PhysicalProperties")
--- Accepts an Axes.
Roblox.Axes = typeOnly("Axes")
--- Accepts a Faces.
Roblox.Faces = typeOnly("Faces")

-- Curves and keys.
--- Accepts a NumberSequenceKeypoint.
Roblox.NumberSequenceKeypoint = typeOnly("NumberSequenceKeypoint")
--- Accepts a FloatCurveKey.
Roblox.FloatCurveKey = typeOnly("FloatCurveKey")
--- Accepts a RotationCurveKey.
Roblox.RotationCurveKey = typeOnly("RotationCurveKey")
--- Accepts a ValueCurveKey.
Roblox.ValueCurveKey = typeOnly("ValueCurveKey")

-- Queries and signals.
--- Accepts a Random.
Roblox.Random = typeOnly("Random")
--- Accepts an OverlapParams.
Roblox.OverlapParams = typeOnly("OverlapParams")
--- Accepts a RaycastParams.
Roblox.RaycastParams = typeOnly("RaycastParams")
--- Accepts a RaycastResult.
Roblox.RaycastResult = typeOnly("RaycastResult")
--- Accepts an RBXScriptSignal.
Roblox.RBXScriptSignal = typeOnly("RBXScriptSignal")
--- Accepts an RBXScriptConnection.
Roblox.RBXScriptConnection = typeOnly("RBXScriptConnection")

-- Engine values.
--- Accepts an AdReward.
Roblox.AdReward = typeOnly("AdReward")
--- Accepts a CatalogSearchParams.
Roblox.CatalogSearchParams = typeOnly("CatalogSearchParams")

--- Accepts a Collection. Roblox docs name this type Collection, but
-- CreateCollection currently returns values whose typeof is CollectionHandle.
-- Accept both spellings.
function Roblox.Collection(): Schema.Schema
	return Schema.fromSpec({
		Kind = "TypeName",
		Nullable = false,
		TypeName = "Collection",
		TypeNameAlt = "CollectionHandle",
	})
end

--- Accepts a Content.
Roblox.Content = typeOnly("Content")
--- Accepts a DockWidgetPluginGuiInfo.
Roblox.DockWidgetPluginGuiInfo = typeOnly("DockWidgetPluginGuiInfo")
--- Accepts an Enum, such as Enum.Material.
Roblox.Enum = typeOnly("Enum")
--- Accepts an InstanceHandle.
Roblox.InstanceHandle = typeOnly("InstanceHandle")
--- Accepts a Secret from HttpService:GetSecret.
Roblox.Secret = typeOnly("Secret")
--- Accepts a SecurityCapabilities.
Roblox.SecurityCapabilities = typeOnly("SecurityCapabilities")
--- Accepts a SharedTable.
Roblox.SharedTable = typeOnly("SharedTable")
--- Accepts a User from User.fromId.
Roblox.User = typeOnly("User")

tableFreeze(Roblox)
return Roblox
