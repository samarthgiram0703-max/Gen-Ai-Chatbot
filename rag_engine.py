"""
rag_engine.py
─────────────
RAG pipeline for Pune real estate customer data.

Flow:
  1. Load & index Excel data with FAISS (text embeddings via sentence-transformers)
  2. For every user query:
       a. Run structured Pandas analysis  (deterministic, always correct)
       b. Retrieve relevant rows via semantic search
       c. Build a context-rich prompt
       d. Call Gemini to produce a human-readable answer grounded in real data
"""

from __future__ import annotations

import re
import textwrap
import warnings
from typing import Any

import numpy as np
import pandas as pd
import requests

warnings.filterwarnings("ignore")


# ─────────────────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────────────────

def lakhs(amount: float) -> str:
    """Format rupees as '₹ X.XX L'."""
    return f"₹ {amount / 1_00_000:.2f} L"


# ─────────────────────────────────────────────────────────────────────────────
# RAGEngine
# ─────────────────────────────────────────────────────────────────────────────

class RAGEngine:
    """
    Parameters
    ----------
    data_path      : path to the Excel file
    gemini_api_key : Gemini API key (from env / .env file)
    embed_model    : sentence-transformers model name for local embeddings
    top_k          : number of rows to retrieve for context
    """

    def __init__(
        self,
        data_path: str,
        gemini_api_key: str,
        embed_model: str = "all-MiniLM-L6-v2",
        top_k: int = 10,
    ):
        self.api_key = gemini_api_key
        self.top_k = top_k
        self._load_data(data_path)
        self._build_index(embed_model)

    # ── Data loading ──────────────────────────────────────────────────────────

    def _load_data(self, path: str) -> None:
        self.df = pd.read_excel(path)

        # Normalise column names to snake_case for internal use
        self.df.columns = [c.strip() for c in self.df.columns]

        # Derived helpers
        self.df["budget_lakhs"] = self.df["Budget (INR)"] / 1_00_000

        # High-intent: Connected OR Call Back Later
        self.df["high_intent"] = self.df["Last Call Status"].isin(
            ["Connected", "Call Back Later"]
        )

        # Free-text representation of each row (used for embedding)
        self.df["_text"] = self.df.apply(self._row_to_text, axis=1)

    def _row_to_text(self, row: pd.Series) -> str:
        return (
            f"Customer {row['Name']} is looking for a {row['Property Type']} "
            f"in {row['Location']} with a budget of {lakhs(row['Budget (INR)'])}. "
            f"Expected possession: {row['Expected Possession']}. "
            f"Last call status: {row['Last Call Status']}. "
            f"Contact: {row['Contact']}."
        )

    # ── FAISS index ───────────────────────────────────────────────────────────

    def _build_index(self, model_name: str) -> None:
        try:
            from sentence_transformers import SentenceTransformer
            import faiss  # noqa: F401

            self._embedder = SentenceTransformer(model_name)
            texts = self.df["_text"].tolist()
            embeddings = self._embedder.encode(texts, show_progress_bar=False)
            embeddings = np.array(embeddings, dtype="float32")

            dim = embeddings.shape[1]
            self._index = faiss.IndexFlatL2(dim)
            self._index.add(embeddings)
            self._use_faiss = True
        except Exception:
            # Graceful fallback: keyword search
            self._use_faiss = False

    # ── Retrieval ─────────────────────────────────────────────────────────────

    def _retrieve(self, query: str) -> pd.DataFrame:
        """Return top-k most relevant rows for the query."""
        if self._use_faiss:
            q_emb = self._embedder.encode([query], show_progress_bar=False)
            q_emb = np.array(q_emb, dtype="float32")
            _, indices = self._index.search(q_emb, self.top_k)
            return self.df.iloc[indices[0]]
        else:
            # Fallback: keyword match in the text column
            q_lower = query.lower()
            mask = self.df["_text"].str.lower().str.contains(
                "|".join(q_lower.split()), na=False
            )
            hits = self.df[mask]
            return hits.head(self.top_k) if len(hits) else self.df.head(self.top_k)

    # ── Structured Pandas analysis ────────────────────────────────────────────

    def _pandas_analysis(self, query: str) -> str:
        """
        Rule-based data analysis that is guaranteed to be numerically correct.
        Returns a structured result string that goes into the LLM prompt.
        """
        q = query.lower()
        df = self.df
        parts: list[str] = []

        # ── Budget questions ──────────────────────────────────────────────────
        budget_match = re.search(r"(\d[\d,\.]*)\s*(lakh|l\b|crore|cr\b)", q)
        budget_val = None
        if budget_match:
            raw = budget_match.group(1).replace(",", "")
            unit = budget_match.group(2)
            budget_val = float(raw) * (1_00_000 if "l" in unit else 1_00_00_000)

        if budget_val:
            if any(w in q for w in ["above", "more than", "greater", "over", ">", "atleast"]):
                sub = df[df["Budget (INR)"] > budget_val]
                parts.append(
                    f"Customers with budget > {lakhs(budget_val)}: {len(sub)}\n"
                    + sub[["Name", "Location", "Property Type", "budget_lakhs"]].to_string(index=False)
                )
            elif any(w in q for w in ["below", "less than", "under", "<"]):
                sub = df[df["Budget (INR)"] < budget_val]
                parts.append(
                    f"Customers with budget < {lakhs(budget_val)}: {len(sub)}\n"
                    + sub[["Name", "Location", "Property Type", "budget_lakhs"]].to_string(index=False)
                )

        # between X and Y lakhs
        between = re.search(
            r"between\s+(\d[\d,\.]*)\s*(?:lakh|l)?\s+and\s+(\d[\d,\.]*)\s*(?:lakh|l)?", q
        )
        if between:
            lo = float(between.group(1).replace(",", "")) * 1_00_000
            hi = float(between.group(2).replace(",", "")) * 1_00_000
            sub = df[(df["Budget (INR)"] >= lo) & (df["Budget (INR)"] <= hi)]
            parts.append(
                f"Customers with budget between {lakhs(lo)} and {lakhs(hi)}: {len(sub)}\n"
                + sub[["Name", "Location", "Property Type", "budget_lakhs"]].to_string(index=False)
            )

        # average budget
        if any(w in q for w in ["average", "avg", "mean"]) and "budget" in q:
            avg = df["Budget (INR)"].mean()
            parts.append(f"Average budget of all customers: {lakhs(avg)}")

        # highest / maximum budget
        if any(w in q for w in ["highest", "maximum", "max", "most expensive", "top budget"]):
            row = df.loc[df["Budget (INR)"].idxmax()]
            parts.append(
                f"Customer with highest budget:\n"
                f"  Name: {row['Name']}, Budget: {lakhs(row['Budget (INR)'])}, "
                f"Location: {row['Location']}, Type: {row['Property Type']}"
            )

        # ── Property type ─────────────────────────────────────────────────────
        for pt in ["2bhk", "3bhk"]:
            if pt in q:
                sub = df[df["Property Type"].str.lower() == pt]
                parts.append(
                    f"Customers looking for {pt.upper()}: {len(sub)}\n"
                    + sub[["Name", "Location", "budget_lakhs", "Last Call Status"]].to_string(index=False)
                )

        # ── Location ──────────────────────────────────────────────────────────
        for loc in df["Location"].unique():
            if loc.lower() in q:
                sub = df[df["Location"].str.lower() == loc.lower()]
                parts.append(
                    f"Customers in {loc}: {len(sub)}\n"
                    + sub[["Name", "Property Type", "budget_lakhs", "Last Call Status"]].to_string(index=False)
                )

        # most popular location
        if any(w in q for w in ["most leads", "popular location", "most customers", "top location"]):
            top = df["Location"].value_counts().head(5)
            parts.append("Lead count by location:\n" + top.to_string())

        # ── Call status ───────────────────────────────────────────────────────
        for status in ["connected", "busy", "not answered", "switched off", "call back later"]:
            if status in q:
                sub = df[df["Last Call Status"].str.lower() == status]
                parts.append(f"Customers with status '{status}': {len(sub)}")

        # ── High intent ───────────────────────────────────────────────────────
        if "high" in q and "intent" in q:
            sub = df[df["high_intent"]]
            parts.append(
                f"High-intent customers (Connected / Call Back Later): {len(sub)}\n"
                + sub[["Name", "Location", "Property Type", "budget_lakhs", "Last Call Status"]].to_string(index=False)
            )

        # ── Possession year ───────────────────────────────────────────────────
        year_match = re.search(r"\b(202[4-9]|20[3-9]\d)\b", q)
        if year_match and "possession" in q:
            year = year_match.group(1)
            sub = df[df["Expected Possession"].str.contains(year, na=False)]
            parts.append(
                f"Customers expecting possession in {year}: {len(sub)}\n"
                + sub[["Name", "Location", "Property Type", "budget_lakhs"]].to_string(index=False)
            )

        # ── Total / count ─────────────────────────────────────────────────────
        if any(w in q for w in ["total", "how many", "count"]) and not parts:
            parts.append(f"Total customers in dataset: {len(df)}")

        return "\n\n".join(parts) if parts else "No specific structured filter matched."

    # ── Stats (for sidebar) ───────────────────────────────────────────────────

    def get_stats(self) -> dict[str, Any]:
        df = self.df
        return {
            "total": len(df),
            "avg_budget": df["Budget (INR)"].mean(),
            "max_budget": df["Budget (INR)"].max(),
            "min_budget": df["Budget (INR)"].min(),
            "locations": df["Location"].nunique(),
            "property_types": df["Property Type"].nunique(),
        }

    # ── Gemini call ───────────────────────────────────────────────────────────

    def _call_gemini(self, prompt: str) -> str:
        if not self.api_key:
            return (
                "⚠️ **GEMINI_API_KEY not set.**\n\n"
                "Add your key to `.env` as `GEMINI_API_KEY=your_key_here`, "
                "then restart the app."
            )

        url = (
            "https://generativelanguage.googleapis.com/v1beta/models/"
            f"gemini-2.5-flash-lite:generateContent?key={self.api_key}"

        )
        payload = {
            "contents": [{"parts": [{"text": prompt}]}],
            "generationConfig": {"temperature": 0.2, "maxOutputTokens": 1024},
        }
        try:
            resp = requests.post(url, json=payload, timeout=30)
            resp.raise_for_status()
            data = resp.json()
            return data["candidates"][0]["content"]["parts"][0]["text"]
        except requests.exceptions.HTTPError as e:
            return f"❌ Gemini API error: {e.response.status_code} – {e.response.text}"
        except Exception as e:
            return f"❌ Request failed: {e}"

    # ── Main query entry point ─────────────────────────────────────────────────

    def query(self, user_question: str) -> str:
        # 1. Structured Pandas answer (deterministic)
        structured = self._pandas_analysis(user_question)

        # 2. Semantic retrieval for context
        relevant_rows = self._retrieve(user_question)
        context_rows = relevant_rows["_text"].tolist()

        # 3. Build RAG prompt
        prompt = textwrap.dedent(f"""
            You are an expert real estate data analyst assistant for a Pune real estate company.
            Answer the user's question ONLY using the structured data analysis and context rows below.
            Do NOT guess or hallucinate numbers. Be precise, concise, and helpful.
            Format your answer clearly with bullet points or numbered lists where appropriate.
            End with a brief 1-2 line actionable summary.

            ══ USER QUESTION ══
            {user_question}

            ══ STRUCTURED DATA ANALYSIS (from Pandas – always numerically correct) ══
            {structured}

            ══ SEMANTICALLY RELEVANT CUSTOMER RECORDS (top {self.top_k} matches) ══
            {chr(10).join(f'• {r}' for r in context_rows)}

            ══ DATASET OVERVIEW ══
            Total customers: {len(self.df)}
            Budget range: {lakhs(self.df['Budget (INR)'].min())} – {lakhs(self.df['Budget (INR)'].max())}
            Locations: {', '.join(self.df['Location'].unique())}
            Property types: {', '.join(self.df['Property Type'].unique())}
            Call statuses: {', '.join(self.df['Last Call Status'].unique())}
        """).strip()

        return self._call_gemini(prompt)