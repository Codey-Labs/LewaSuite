--!strict
--!optimize 2
-- Shared public types for LewaSchema. This module returns an empty table;
-- every module names the same concrete shapes from here.
local Enums = require(script.Parent.Enums)

-- Every Luau and Roblox runtime value accepted by a schema.
export type Value =
	nil
	| boolean
	| number
	| string
	| table
	| buffer
	| thread
	| userdata
	| vector
	| ((...Value) -> ...Value)

export type TableValue = { [string]: Value }

export type Key = boolean | number | string | table | buffer | thread | userdata | vector | ((...Value) -> ...Value)

export type Map = { [Key]: Value }

export type IssueCode = Enums.Code

export type Issue = {
	Path: string,
	Code: IssueCode,
	Message: string,
}

export type Success<T> = {
	OK: true,
	Value: T,
}

export type Failure = {
	OK: false,
	Issues: { Issue },
}

export type Result<T> = Success<T> | Failure

-- Internal structural views used by the compiler so core modules never name
-- Roblox globals in their type surface.
export type SchemaRef = { Description: string? }

export type InstanceLike = {
	ClassName: string,
	IsA: (InstanceLike, string) -> boolean,
}

export type VectorLike = {
	X: number,
	Y: number,
	Z: number?,
}

export type DateTimeLike = {
	UnixTimestamp: number,
}

export type NumberRangeLike = {
	Min: number,
	Max: number,
}

export type KeypointLike = {
	Value: number,
}

export type NumberSequenceLike = {
	Keypoints: { KeypointLike },
}

export type TweenInfoLike = {
	Time: number,
}

export type EnumItemLike = {
	EnumType: Value,
}

return table.freeze({})
