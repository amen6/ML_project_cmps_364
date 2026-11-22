"""Shared ids and column names for the knowledge graph.

Every member imports ids from here, so the same thing always has the same name.
Owner: Member 1. Change only through a pull request that everyone sees.
"""

import hashlib

NODE_TYPES = ("dish", "ing", "level", "allergen", "cond")

RELATIONS = (
    "contains",      # Dish -> Ingredient
    "has_level",     # Ingredient or Dish -> Level
    "in_group",      # Ingredient -> Allergen
    "limit_for",     # Level -> Condition
    "avoid_for",     # Level -> Condition
    "may_contain",   # Dish -> Ingredient (predicted by M1)
)

SOURCES = ("recipe1m", "aub", "fao", "usda", "llm", "manual", "m1")
STATUSES = ("extracted", "verified", "predicted", "removed")

EDGE_COLUMNS = (
    "edge_id", "head", "relation", "tail", "source", "source_ref",
    "confidence", "status", "evidence", "split",
)
NODE_COLUMNS = ("node_id", "type", "name", "name_ar")


def dish_id(slug: str, origin: str = "arab") -> str:
    """dish:arab:<slug> or dish:r1m:<recipe id>."""
    return f"dish:{origin}:{slug}"


def ing_id(usda_id: int | str) -> str:
    return f"ing:{usda_id}"


def level_id(nutrient: str, level: str) -> str:
    return f"level:{nutrient}:{level}"


def allergen_id(name: str) -> str:
    return f"allergen:{name}"


def cond_id(name: str) -> str:
    return f"cond:{name}"


def edge_id(head: str, relation: str, tail: str, source: str) -> str:
    """Deterministic short hash, so an edge keeps its id through every rebuild."""
    if relation not in RELATIONS:
        raise ValueError(f"unknown relation: {relation}")
    key = f"{head}|{relation}|{tail}|{source}".encode()
    return "e_" + hashlib.sha1(key).hexdigest()[:12]
