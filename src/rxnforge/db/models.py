"""SQLAlchemy schema for optional reaction metadata storage."""

from __future__ import annotations

from datetime import datetime

from sqlalchemy import Boolean, DateTime, Integer, String, Text, UniqueConstraint
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column


class Base(DeclarativeBase):
    """Base class for SQLAlchemy models."""


class ReactionRecord(Base):
    """Raw and canonical reaction metadata."""

    __tablename__ = "reactions"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    source: Mapped[str] = mapped_column(String(64), nullable=False, default="USPTO")
    split: Mapped[str] = mapped_column(String(32), nullable=False, index=True)
    reactants_smiles: Mapped[str] = mapped_column(Text, nullable=False)
    products_smiles: Mapped[str] = mapped_column(Text, nullable=False)
    canonical_reactants: Mapped[str] = mapped_column(Text, nullable=False, default="")
    canonical_products: Mapped[str] = mapped_column(Text, nullable=False, default="")
    is_valid: Mapped[bool] = mapped_column(Boolean, nullable=False, default=True)
    created_at: Mapped[datetime] = mapped_column(DateTime, nullable=False, default=datetime.utcnow)


class MoleculeRecord(Base):
    """Optional molecule-level metadata extracted from reactions."""

    __tablename__ = "molecules"
    __table_args__ = (UniqueConstraint("canonical_smiles", name="uq_molecules_canonical_smiles"),)

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    smiles: Mapped[str] = mapped_column(Text, nullable=False)
    canonical_smiles: Mapped[str] = mapped_column(Text, nullable=False, index=True)
    num_atoms: Mapped[int] = mapped_column(Integer, nullable=False)
    num_bonds: Mapped[int] = mapped_column(Integer, nullable=False)
