---
description: "Use LewaSchema Roblox types, special methods, and type-check schemas in Roblox Studio."
---

# Roblox types

Roblox schemas check values with `typeof(value) == name`. They run in Roblox Studio and have every common method. There are 48 named schemas, plus `DataType(name)` from the core page for future types and the global `Enum` root.

:::tip
Build and reuse one schema per shape. `:Validate` and `:IsValid` reuse the compiled check function.
:::

:::warning
`Secret()` needs a stored secret that `HttpService:GetSecret` can read. A missing secret raises from `HttpService:GetSecret` before validation.
:::

:::note
Roblox docs name the collection type `Collection`, but `CollectionService:CreateCollection` currently returns values with `typeof == "CollectionHandle"`. `Collection()` accepts both spellings.
:::

## Special-method types

### Instance(className?)

Accepts any Instance. With `className`, also requires `IsA(className)`. `:className(name)` requires the exact class. A bad class name fails validation, not raises.

```text
Instance(className?): Schema
```

```lua
local LewaSchema = require(path.to.LewaSchema)

print(LewaSchema.Instance():IsValid(workspace)) -- true
```

### EnumItem(enumType?)

Accepts any EnumItem. With `enumType`, requires items from that exact Enum.

```text
EnumItem(enumType?): Schema
```

```lua
local LewaSchema = require(path.to.LewaSchema)

print(LewaSchema.EnumItem(Enum.Material):IsValid(Enum.Material.Plastic)) -- true
```

### Vector2()

Accepts a Vector2. Supports `:min(v)`, `:max(v)`, `:magnitude(min, max?)`, and `:coerce()` from a table with `x` and `y`.

```text
Vector2(): Schema
```

```lua
local LewaSchema = require(path.to.LewaSchema)

print(LewaSchema.Vector2():IsValid(Vector2.new(2, 3))) -- true
```

### Vector3()

Accepts a Vector3. Supports `:min(v)`, `:max(v)`, `:magnitude(min, max?)`, and `:coerce()` from a table with `x`, `y`, and `z`.

```text
Vector3(): Schema
```

```lua
local LewaSchema = require(path.to.LewaSchema)

print(LewaSchema.Vector3():IsValid(Vector3.new(2, 3, 4))) -- true
```

### DateTime()

Accepts a DateTime. Supports `:min(unix)`, `:max(unix)`, and `:coerce()` from Unix seconds or an ISO 8601 string.

```text
DateTime(): Schema
```

```lua
local LewaSchema = require(path.to.LewaSchema)

print(LewaSchema.DateTime():IsValid(DateTime.now())) -- true
```

### NumberRange()

Accepts a NumberRange. `:min(n)` requires `Min >= n`; `:max(n)` requires `Max <= n`.

```text
NumberRange(): Schema
```

```lua
local LewaSchema = require(path.to.LewaSchema)

print(LewaSchema.NumberRange():IsValid(NumberRange.new(10, 100))) -- true
```

### NumberSequence()

Accepts a NumberSequence. `:min(n)` and `:max(n)` check the `Value` of every keypoint.

```text
NumberSequence(): Schema
```

```lua
local LewaSchema = require(path.to.LewaSchema)

print(LewaSchema.NumberSequence():IsValid(NumberSequence.new(0.5))) -- true
```

### TweenInfo()

Accepts a TweenInfo. Supports `:time(min, max?)` in seconds.

```text
TweenInfo(): Schema
```

```lua
local LewaSchema = require(path.to.LewaSchema)

print(LewaSchema.TweenInfo():IsValid(TweenInfo.new(1))) -- true
```

### CFrame()

Accepts a CFrame.

```text
CFrame(): Schema
```

```lua
local LewaSchema = require(path.to.LewaSchema)

print(LewaSchema.CFrame():IsValid(CFrame.new(1, 2, 3))) -- true
```

### Color3()

Accepts a Color3.

```text
Color3(): Schema
```

```lua
local LewaSchema = require(path.to.LewaSchema)

print(LewaSchema.Color3():IsValid(Color3.fromRGB(255, 200, 0))) -- true
```

### UDim()

Accepts a UDim.

```text
UDim(): Schema
```

```lua
local LewaSchema = require(path.to.LewaSchema)

print(LewaSchema.UDim():IsValid(UDim.new(1, 0))) -- true
```

### UDim2()

Accepts a UDim2.

```text
UDim2(): Schema
```

```lua
local LewaSchema = require(path.to.LewaSchema)

print(LewaSchema.UDim2():IsValid(UDim2.new(1, 0, 1, 0))) -- true
```

### BrickColor()

Accepts a BrickColor.

```text
BrickColor(): Schema
```

```lua
local LewaSchema = require(path.to.LewaSchema)

print(LewaSchema.BrickColor():IsValid(BrickColor.new("Bright red"))) -- true
```

## Type-check schemas

### Ray()

Accepts a Ray.

```text
Ray(): Schema
```

```lua
local LewaSchema = require(path.to.LewaSchema)

print(LewaSchema.Ray():IsValid(Ray.new(Vector3.zero, Vector3.new(0, 0, 1)))) -- true
```

### Rect()

Accepts a Rect.

```text
Rect(): Schema
```

```lua
local LewaSchema = require(path.to.LewaSchema)

print(LewaSchema.Rect():IsValid(Rect.new(0, 0, 100, 50))) -- true
```

### Region3()

Accepts a Region3.

```text
Region3(): Schema
```

```lua
local LewaSchema = require(path.to.LewaSchema)

print(LewaSchema.Region3():IsValid(Region3.new(Vector3.zero, Vector3.new(4, 4, 4)))) -- true
```

### Region3int16()

Accepts a Region3int16.

```text
Region3int16(): Schema
```

```lua
local LewaSchema = require(path.to.LewaSchema)

local region = Region3int16.new(Vector3int16.new(0, 0, 0), Vector3int16.new(1, 1, 1))
print(LewaSchema.Region3int16():IsValid(region)) -- true
```

### Vector2int16()

Accepts a Vector2int16.

```text
Vector2int16(): Schema
```

```lua
local LewaSchema = require(path.to.LewaSchema)

print(LewaSchema.Vector2int16():IsValid(Vector2int16.new(1, 2))) -- true
```

### Vector3int16()

Accepts a Vector3int16.

```text
Vector3int16(): Schema
```

```lua
local LewaSchema = require(path.to.LewaSchema)

print(LewaSchema.Vector3int16():IsValid(Vector3int16.new(1, 2, 3))) -- true
```

### PathWaypoint()

Accepts a PathWaypoint.

```text
PathWaypoint(): Schema
```

```lua
local LewaSchema = require(path.to.LewaSchema)

print(LewaSchema.PathWaypoint():IsValid(PathWaypoint.new(Vector3.zero, Enum.PathWaypointAction.Walk))) -- true
```

### Path2DControlPoint()

Accepts a Path2DControlPoint.

```text
Path2DControlPoint(): Schema
```

```lua
local LewaSchema = require(path.to.LewaSchema)

print(LewaSchema.Path2DControlPoint():IsValid(Path2DControlPoint.new())) -- true
```

### ColorSequence()

Accepts a ColorSequence.

```text
ColorSequence(): Schema
```

```lua
local LewaSchema = require(path.to.LewaSchema)

print(LewaSchema.ColorSequence():IsValid(ColorSequence.new(Color3.new(1, 0, 0)))) -- true
```

### ColorSequenceKeypoint()

Accepts a ColorSequenceKeypoint.

```text
ColorSequenceKeypoint(): Schema
```

```lua
local LewaSchema = require(path.to.LewaSchema)

local point = ColorSequenceKeypoint.new(0, Color3.new(1, 0, 0))
print(LewaSchema.ColorSequenceKeypoint():IsValid(point)) -- true
```

### Font()

Accepts a Font.

```text
Font(): Schema
```

```lua
local LewaSchema = require(path.to.LewaSchema)

local font = Font.new("rbxasset://fonts/families/SourceSansPro.json")
print(LewaSchema.Font():IsValid(font)) -- true
```

### PhysicalProperties()

Accepts a PhysicalProperties.

```text
PhysicalProperties(): Schema
```

```lua
local LewaSchema = require(path.to.LewaSchema)

print(LewaSchema.PhysicalProperties():IsValid(PhysicalProperties.new(Enum.Material.Plastic))) -- true
```

### Axes()

Accepts an Axes.

```text
Axes(): Schema
```

```lua
local LewaSchema = require(path.to.LewaSchema)

print(LewaSchema.Axes():IsValid(Axes.new(Enum.Axis.X))) -- true
```

### Faces()

Accepts a Faces.

```text
Faces(): Schema
```

```lua
local LewaSchema = require(path.to.LewaSchema)

print(LewaSchema.Faces():IsValid(Faces.new(Enum.NormalId.Top))) -- true
```

### NumberSequenceKeypoint()

Accepts a NumberSequenceKeypoint.

```text
NumberSequenceKeypoint(): Schema
```

```lua
local LewaSchema = require(path.to.LewaSchema)

print(LewaSchema.NumberSequenceKeypoint():IsValid(NumberSequenceKeypoint.new(0, 1))) -- true
```

### FloatCurveKey()

Accepts a FloatCurveKey.

```text
FloatCurveKey(): Schema
```

```lua
local LewaSchema = require(path.to.LewaSchema)

local key = FloatCurveKey.new(0, 1, Enum.KeyInterpolationMode.Linear)
print(LewaSchema.FloatCurveKey():IsValid(key)) -- true
```

### RotationCurveKey()

Accepts a RotationCurveKey.

```text
RotationCurveKey(): Schema
```

```lua
local LewaSchema = require(path.to.LewaSchema)

local key = RotationCurveKey.new(0, CFrame.new(), Enum.KeyInterpolationMode.Linear)
print(LewaSchema.RotationCurveKey():IsValid(key)) -- true
```

### ValueCurveKey()

Accepts a ValueCurveKey.

```text
ValueCurveKey(): Schema
```

```lua
local LewaSchema = require(path.to.LewaSchema)

local key = ValueCurveKey.new(0, 1, Enum.KeyInterpolationMode.Linear)
print(LewaSchema.ValueCurveKey():IsValid(key)) -- true
```

### Random()

Accepts a Random.

```text
Random(): Schema
```

```lua
local LewaSchema = require(path.to.LewaSchema)

print(LewaSchema.Random():IsValid(Random.new(1))) -- true
```

### OverlapParams()

Accepts an OverlapParams.

```text
OverlapParams(): Schema
```

```lua
local LewaSchema = require(path.to.LewaSchema)

print(LewaSchema.OverlapParams():IsValid(OverlapParams.new())) -- true
```

### RaycastParams()

Accepts a RaycastParams.

```text
RaycastParams(): Schema
```

```lua
local LewaSchema = require(path.to.LewaSchema)

print(LewaSchema.RaycastParams():IsValid(RaycastParams.new())) -- true
```

### RaycastResult()

Accepts a RaycastResult.

```text
RaycastResult(): Schema
```

```lua
local LewaSchema = require(path.to.LewaSchema)

local hit = workspace:Raycast(Vector3.new(0, 10, 0), Vector3.new(0, -20, 0))
print(LewaSchema.RaycastResult():IsValid(hit)) -- true
```

### RBXScriptSignal()

Accepts an RBXScriptSignal.

```text
RBXScriptSignal(): Schema
```

```lua
local LewaSchema = require(path.to.LewaSchema)

print(LewaSchema.RBXScriptSignal():IsValid(workspace.Changed)) -- true
```

### RBXScriptConnection()

Accepts an RBXScriptConnection.

```text
RBXScriptConnection(): Schema
```

```lua
local LewaSchema = require(path.to.LewaSchema)

local connection = workspace.Changed:Connect(function() end)
print(LewaSchema.RBXScriptConnection():IsValid(connection)) -- true
connection:Disconnect()
```

### AdReward()

Accepts an AdReward.

```text
AdReward(): Schema
```

```lua
local LewaSchema = require(path.to.LewaSchema)

local reward = game:GetService("AdService"):CreateAdRewardFromDevProductId(123456)
print(LewaSchema.AdReward():IsValid(reward)) -- true
```

### CatalogSearchParams()

Accepts a CatalogSearchParams.

```text
CatalogSearchParams(): Schema
```

```lua
local LewaSchema = require(path.to.LewaSchema)

print(LewaSchema.CatalogSearchParams():IsValid(CatalogSearchParams.new())) -- true
```

### Collection()

Accepts a Collection from `CollectionService:CreateCollection`, or its current `CollectionHandle` value type.

```text
Collection(): Schema
```

```lua
local LewaSchema = require(path.to.LewaSchema)

local collection = game:GetService("CollectionService"):CreateCollection("Part")
print(LewaSchema.Collection():IsValid(collection)) -- true
```

### Content()

Accepts a Content.

```text
Content(): Schema
```

```lua
local LewaSchema = require(path.to.LewaSchema)

print(LewaSchema.Content():IsValid(Content.fromUri("rbxassetid://1"))) -- true
```

### DockWidgetPluginGuiInfo()

Accepts a DockWidgetPluginGuiInfo.

```text
DockWidgetPluginGuiInfo(): Schema
```

```lua
local LewaSchema = require(path.to.LewaSchema)

local info = DockWidgetPluginGuiInfo.new(Enum.InitialDockState.Float, true, false, 200, 300, 150, 150)
print(LewaSchema.DockWidgetPluginGuiInfo():IsValid(info)) -- true
```

### Enum()

Accepts an Enum, such as `Enum.Material`. `LewaSchema.Enums` is the static issue code table, so use `DataType("Enums")` to check the global `Enum` root.

```text
Enum(): Schema
```

```lua
local LewaSchema = require(path.to.LewaSchema)

print(LewaSchema.Enum():IsValid(Enum.Material)) -- true
```

### InstanceHandle()

Accepts an InstanceHandle.

```text
InstanceHandle(): Schema
```

```lua
local LewaSchema = require(path.to.LewaSchema)

print(LewaSchema.InstanceHandle():IsValid(InstanceHandle.new(workspace))) -- true
```

### Secret()

Accepts a Secret from `HttpService:GetSecret`.

```text
Secret(): Schema
```

```lua
local LewaSchema = require(path.to.LewaSchema)

local secret = game:GetService("HttpService"):GetSecret("my_secret")
print(LewaSchema.Secret():IsValid(secret)) -- true
```

### SecurityCapabilities()

Accepts a SecurityCapabilities.

```text
SecurityCapabilities(): Schema
```

```lua
local LewaSchema = require(path.to.LewaSchema)

print(LewaSchema.SecurityCapabilities():IsValid(SecurityCapabilities.new())) -- true
```

### SharedTable()

Accepts a SharedTable.

```text
SharedTable(): Schema
```

```lua
local LewaSchema = require(path.to.LewaSchema)

print(LewaSchema.SharedTable():IsValid(SharedTable.new())) -- true
```

### User()

Accepts a User.

```text
User(): Schema
```

```lua
local LewaSchema = require(path.to.LewaSchema)

print(LewaSchema.User():IsValid(User.fromId(1))) -- true
```

## Special methods

### :isA(className)

Adds an `IsA(className)` check to an Instance schema. A bad class name fails validation with an issue, not an error.

```text
schema:isA(className): Schema
```

```lua
local LewaSchema = require(path.to.LewaSchema)

local PartSchema = LewaSchema.Instance():isA("BasePart")
print(PartSchema:IsValid(workspace.Baseplate)) -- true
```

### :className(name)

Requires the exact `ClassName` on an Instance schema.

```text
schema:className(name): Schema
```

```lua
local LewaSchema = require(path.to.LewaSchema)

local PartSchema = LewaSchema.Instance():className("Part")
print(PartSchema:IsValid(Instance.new("Part"))) -- true
```

### :magnitude(min, max?)

Requires a Vector2 or Vector3 length to be at least `min` and at most `max`. Bounds are inclusive. `min` must be 0 or more; `max` is optional.

```text
schema:magnitude(min, max?): Schema
```

```lua
local LewaSchema = require(path.to.LewaSchema)

local Reach = LewaSchema.Vector3():magnitude(1, 10)
print(Reach:IsValid(Vector3.new(3, 4, 0))) -- true
```

### :time(min, max?)

Requires a TweenInfo `Time` in seconds to be at least `min` and at most `max`. `min` must be 0 or more; `max` is optional.

```text
schema:time(min, max?): Schema
```

```lua
local LewaSchema = require(path.to.LewaSchema)

local Duration = LewaSchema.TweenInfo():time(0.1, 10)
print(Duration:IsValid(TweenInfo.new(0.5))) -- true
```

### Combine the methods

```lua
local LewaSchema = require(path.to.LewaSchema)

local SpawnConfig = LewaSchema.Object({
	Spawn = LewaSchema.CFrame(),
	Size = LewaSchema.Vector3():min(0.1):max(512),
	Tint = LewaSchema.Color3(),
	Range = LewaSchema.NumberRange():min(0):max(500),
	Fade = LewaSchema.NumberSequence():min(0):max(1),
	Duration = LewaSchema.TweenInfo():time(0.1, 10),
	LabelFont = LewaSchema.Font(),
	Allowed = LewaSchema.Array(LewaSchema.Instance("Player")):max(8),
	Material = LewaSchema.EnumItem(Enum.Material),
	Expires = LewaSchema.Nil(LewaSchema.DateTime():coerce():min(1700000000)),
	Thumbnail = LewaSchema.Nil(LewaSchema.Content()),
	Payload = LewaSchema.Buffer():max(4096),
	Bed = LewaSchema.PhysicalProperties(),
	Surface = LewaSchema.Faces(),
	Grip = LewaSchema.Axes(),
	Edge = LewaSchema.Rect(),
	Probe = LewaSchema.Ray(),
	Area = LewaSchema.Region3(),
})

local result = SpawnConfig:Validate({
	Spawn = CFrame.new(0, 5, 0),
	Size = Vector3.new(4, 1, 4),
	Tint = Color3.fromRGB(255, 200, 0),
	Range = NumberRange.new(10, 100),
	Fade = NumberSequence.new({
		NumberSequenceKeypoint.new(0, 1),
		NumberSequenceKeypoint.new(1, 0),
	}),
	Duration = TweenInfo.new(0.5),
	LabelFont = Font.fromEnum(Enum.Font.Gotham),
	Allowed = {},
	Material = Enum.Material.Plastic,
	Expires = "2027-01-01T00:00:00Z",
	Payload = buffer.fromstring("ok"),
	Bed = PhysicalProperties.new(Enum.Material.Plastic),
	Surface = Faces.new(Enum.NormalId.Top),
	Grip = Axes.new(Enum.Axis.X),
	Edge = Rect.new(0, 0, 100, 50),
	Probe = Ray.new(Vector3.zero, Vector3.new(0, 0, 1)),
	Area = Region3.new(Vector3.zero, Vector3.new(4, 4, 4)),
})

print(result.OK, result.Value.Expires:ToIsoDate()) -- true 2027-01-01T00:00:00Z
```
