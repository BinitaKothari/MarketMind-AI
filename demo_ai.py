
import pandas as pd


def generate_insight(df, question):
    """
    Rule-based marketing analytics assistant.
    Uses calculated metrics, not a language model.
    """

    if df.empty:
        return "No data available for the selected filters."

    question = question.lower().strip()

    channel_data = df.groupby("Channel").agg(
        Spend=("Marketing_Spend", "sum"),
        Revenue=("Attributed_Revenue", "sum")
    )

    channel_data = channel_data[channel_data["Spend"] > 0].copy()

    if channel_data.empty:
        return "No positive marketing spend found."

    channel_data["ROI"] = (
        (channel_data["Revenue"] - channel_data["Spend"])
        / channel_data["Spend"] * 100
    )

    total_spend = df["Marketing_Spend"].sum()
    total_revenue = df["Attributed_Revenue"].sum()

    overall_roi = (
        (total_revenue - total_spend) / total_spend * 100
        if total_spend > 0 else 0
    )

    if "highest" in question and "roi" in question:
        best = channel_data["ROI"].idxmax()
        value = channel_data.loc[best, "ROI"]

        return (
            f"**{best}** has the highest illustrative ROI "
            f"at **{value:.1f}%**.\n\n"
            "This suggests strong attributed returns in the "
            "synthetic data. Validate incremental impact and "
            "channel saturation before reallocating budgets."
        )

    elif "lowest" in question and "roi" in question:
        worst = channel_data["ROI"].idxmin()
        value = channel_data.loc[worst, "ROI"]

        return (
            f"**{worst}** has the lowest illustrative ROI "
            f"at **{value:.1f}%**.\n\n"
            "Investigate campaign targeting, media efficiency, "
            "and creative performance before making changes."
        )

    elif "spend" in question:
        highest = channel_data["Spend"].idxmax()
        value = channel_data.loc[highest, "Spend"]

        return (
            f"**{highest}** received the highest marketing "
            f"investment at **${value:,.0f}**.\n\n"
            f"Total selected marketing spend is "
            f"**${total_spend:,.0f}**."
        )

    elif "recommend" in question or "budget" in question:
        best = channel_data["ROI"].idxmax()
        worst = channel_data["ROI"].idxmin()

        return (
            "**Illustrative marketing recommendations**\n\n"
            f"- Review **{best}**, the highest-ROI channel, "
            "for potential incremental investment.\n"
            f"- Investigate **{worst}**, the lowest-ROI channel, "
            "for efficiency opportunities.\n"
            "- Examine response curves and marginal ROI "
            "before changing the media mix.\n\n"
            "These are directional observations, not "
            "validated budget optimization results."
        )

    elif "summary" in question or "overview" in question:
        return (
            "**Marketing Performance Summary**\n\n"
            f"- Total Spend: **${total_spend:,.0f}**\n"
            f"- Attributed Revenue: **${total_revenue:,.0f}**\n"
            f"- Illustrative ROI: **{overall_roi:.1f}%**\n"
            f"- Channels Analyzed: **{len(channel_data)}**\n\n"
            "All figures are based on synthetic data."
        )

    else:
        return (
            "I can currently answer these questions:\n\n"
            "- Which channel has the highest ROI?\n"
            "- Which channel has the lowest ROI?\n"
            "- Which channel has the highest spend?\n"
            "- Give me a performance summary.\n"
            "- Recommend marketing budget improvements.\n\n"
            "More natural-language capabilities will be "
            "added when we integrate Claude."
        )
