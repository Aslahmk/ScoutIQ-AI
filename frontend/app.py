
import requests
import pandas as pd
import streamlit as st
import plotly.express as px


API_URL = "http://127.0.0.1:8000"


st.set_page_config(
    page_title="ScoutIQ AI",
    page_icon="⚽",
    layout="wide",
    initial_sidebar_state="expanded"
)


st.markdown("""
<style>

.block-container {
    padding-top: 2rem;
    max-width: 1400px;
}

[data-testid="stMetric"] {
    background: rgba(100, 116, 139, 0.10);
    border: 1px solid rgba(100, 116, 139, 0.25);
    padding: 18px;
    border-radius: 12px;
}

.stButton > button {
    border-radius: 8px;
    font-weight: 600;
}

</style>
""", unsafe_allow_html=True)


def api_get(endpoint):

    response = requests.get(
        f"{API_URL}/{endpoint}",
        timeout=15
    )

    response.raise_for_status()

    return response.json()


def scout(query, top_k):

    response = requests.post(
        f"{API_URL}/scout",
        json={
            "query": query,
            "top_k": top_k,
            "candidate_k": 20
        },
        timeout=240
    )

    response.raise_for_status()

    return response.json()


# Sidebar

with st.sidebar:

    st.title("⚽ ScoutIQ AI")

    st.caption(
        "Evidence-based football intelligence"
    )

    page = st.radio(
        "Navigation",
        [
            "AI Scouting Assistant",
            "Player Database",
            "System Architecture"
        ]
    )

    st.divider()

    st.subheader("System status")

    try:

        health = api_get("health")

        if health["status"] == "ready":
            st.success("Backend connected")
        else:
            st.warning("Backend initializing")

    except requests.RequestException:

        st.error("Backend unavailable")

        st.code(
            "python -m uvicorn backend.api:app "
            "--port 8000",
            language="bash"
        )

        st.stop()

    st.divider()

    st.caption("Embedding: MiniLM-L6-v2")
    st.caption("Vector database: Qdrant")
    st.caption("Language model: Llama 3.2 3B")
    st.caption("Data source: StatsBomb")


# PAGE 1: AI SCOUTING

if page == "AI Scouting Assistant":

    st.title("AI Scouting Assistant")

    st.caption(
        "Discover football players through natural "
        "language queries and evidence-based analysis."
    )

    try:

        summary = api_get("dataset")

        col1, col2, col3 = st.columns(3)

        col1.metric(
            "Player profiles",
            summary["total_players"]
        )

        col2.metric(
            "National teams",
            summary["total_teams"]
        )

        col3.metric(
            "Competition",
            "World Cup 2022"
        )

    except requests.RequestException:

        st.warning("Dataset summary unavailable")

    st.divider()

    st.subheader("Search for players")

    examples = [
        "Enter your own question",
        "Midfielders with the most passes",
        "Players with at least 2 shots",
        "French midfielders with over 30 passes",
        "Find creative French midfielders with at least 30 passes",
        "Find aggressive attacking players"
    ]

    example = st.selectbox(
        "Example scouting questions",
        examples
    )

    query = st.text_area(
        "Scouting question",
        value=(
            ""
            if example == examples[0]
            else example
        ),
        placeholder=(
            "Describe the type of player "
            "you are looking for..."
        ),
        height=100,
        key=f"query_{examples.index(example)}"
    )

    top_k = st.slider(
        "Number of players",
        min_value=1,
        max_value=10,
        value=3
    )

    if st.button(
        "Analyse players",
        type="primary",
        use_container_width=True
    ):

        if not query.strip():

            st.warning(
                "Please enter a scouting question."
            )

        else:

            st.session_state.pop(
                "scouting_result", None
            )

            try:

                with st.spinner(
                    "Retrieving and analysing "
                    "football evidence..."
                ):

                    result = scout(query, top_k)

                st.session_state[
                    "scouting_result"
                ] = result

            except requests.RequestException as error:

                st.error(
                    f"Scouting request failed: {error}"
                )

    result = st.session_state.get(
        "scouting_result"
    )

    if result:

        st.divider()

        st.subheader("Scouting report")

        st.caption(
            f"Question: {result['query']}"
        )

        status = result.get("status")

        citation = result.get(
            "citation_status", "unknown"
        )

        if status == "generation_failed":

            st.warning(
                "Language model generation failed. "
                "Retrieved evidence is shown below."
            )

        elif status == "truncated":

            st.warning(
                "The generated answer may be incomplete."
            )

        if citation in ("invalid", "missing"):

            st.warning(
                "Citation checks did not pass. "
                "Verify the report against the evidence."
            )

        st.markdown(result["answer"])

        latency = result["latency"]

        col1, col2, col3 = st.columns(3)

        col1.metric(
            "Retrieval time",
            f"{latency['retrieval']:.3f}s"
        )

        col2.metric(
            "Generation time",
            f"{latency['generation']:.3f}s"
        )

        col3.metric(
            "Total response",
            f"{latency['total']:.3f}s"
        )

        st.caption(
            "Generation method: "
            + result.get(
                "generation_method", "unknown"
            )
        )

        st.caption(
            "Citation ID validation: " + citation
        )

        st.subheader("Retrieved player evidence")

        sources = result.get("sources", [])

        if sources:

            df = pd.DataFrame(sources)

            columns = [
                "source_id",
                "player",
                "team",
                "position_group",
                "passes",
                "shots",
                "interceptions",
                "dribbles",
                "pressures",
                "duels"
            ]

            available = [
                col for col in columns
                if col in df.columns
            ]

            st.dataframe(
                df[available],
                use_container_width=True,
                hide_index=True
            )

            stats = [
                col for col in [
                    "passes",
                    "shots",
                    "interceptions",
                    "dribbles",
                    "pressures",
                    "duels"
                ]
                if col in df.columns
            ]

            if stats:

                stat = st.selectbox(
                    "Compare player statistics",
                    stats
                )

                fig = px.bar(
                    df,
                    x="player",
                    y=stat,
                    color="team",
                    text_auto=True,
                    title=f"Recorded {stat.title()}"
                )

                fig.update_layout(
                    xaxis_title="Player",
                    yaxis_title=stat.title()
                )

                st.plotly_chart(
                    fig,
                    use_container_width=True
                )

            for source in sources:

                title = (
                    f"[{source.get('source_id', '?')}] "
                    f"{source.get('player', 'Unknown')}"
                )

                with st.expander(title):

                    st.write(
                        source.get(
                            "profile",
                            "Profile unavailable"
                        )
                    )

                    st.json(source)

        with st.expander("Retrieval plan"):

            st.json(result["plan"])

        with st.expander("Citation validation"):

            st.json(
                result.get(
                    "citation_details", {}
                )
            )

        with st.expander("LLM generation metrics"):

            st.json(
                result.get(
                    "generation_metrics", {}
                )
            )

        with st.expander("Retrieved RAG context"):

            st.text(
                result.get("context", "")
            )

        st.download_button(
            "Download scouting report",
            data=result["answer"],
            file_name="scoutiq_report.txt",
            mime="text/plain"
        )

    st.info(
        "Dataset limitation: statistics represent "
        "recorded events from one Argentina-France "
        "match, not season-long performance."
    )


# PAGE 2: PLAYER DATABASE

elif page == "Player Database":

    st.title("Player Database")

    st.caption(
        "Explore the structured football dataset."
    )

    try:

        df = pd.DataFrame(
            api_get("players")
        )

        if df.empty:

            st.warning("No players available")
            st.stop()

        col1, col2 = st.columns(2)

        with col1:

            teams = ["All"] + sorted(
                df["team"].dropna().unique().tolist()
            )

            team = st.selectbox(
                "Team",
                teams
            )

        with col2:

            positions = ["All"] + sorted(
                df["position_group"]
                .dropna()
                .unique()
                .tolist()
            )

            position = st.selectbox(
                "Position",
                positions
            )

        search = st.text_input(
            "Search player name"
        )

        filtered = df.copy()

        if team != "All":

            filtered = filtered[
                filtered["team"] == team
            ]

        if position != "All":

            filtered = filtered[
                filtered["position_group"]
                == position
            ]

        if search:

            filtered = filtered[
                filtered["player"].str.contains(
                    search,
                    case=False,
                    na=False,
                    regex=False
                )
            ]

        st.metric(
            "Matching players",
            len(filtered)
        )

        columns = [
            "player",
            "team",
            "position_group",
            "passes",
            "shots",
            "interceptions",
            "dribbles",
            "pressures",
            "duels"
        ]

        available = [
            col for col in columns
            if col in filtered.columns
        ]

        st.dataframe(
            filtered[available],
            use_container_width=True,
            hide_index=True
        )

        stats = [
            col for col in columns[3:]
            if col in filtered.columns
        ]

        if stats and not filtered.empty:

            stat = st.selectbox(
                "Rank players by",
                stats
            )

            ranked = filtered.nlargest(
                10, stat
            )

            fig = px.bar(
                ranked,
                x=stat,
                y="player",
                color="team",
                orientation="h",
                text_auto=True,
                title=f"Top players by {stat}"
            )

            fig.update_layout(
                yaxis={
                    "categoryorder": "total ascending"
                }
            )

            st.plotly_chart(
                fig,
                use_container_width=True
            )

        st.download_button(
            "Download filtered dataset",
            data=filtered.to_csv(index=False),
            file_name="scoutiq_players.csv",
            mime="text/csv"
        )

    except requests.RequestException as error:

        st.error(str(error))


# PAGE 3: SYSTEM ARCHITECTURE

elif page == "System Architecture":

    st.title("System Architecture")

    st.caption(
        "Advanced Hybrid Retrieval-Augmented Generation"
    )

    st.graphviz_chart("""
    digraph ScoutIQ {

        rankdir=TB;
        node [shape=box, style=rounded];

        User [label="User Query"];
        API [label="FastAPI Backend"];
        Router [label="Query Router"];

        Structured [label="Structured Retrieval"];
        BM25 [label="BM25 Keyword Search"];
        Semantic [label="Qdrant Semantic Search"];

        Fusion [label="Reciprocal Rank Fusion"];
        Rerank [label="Cross-Encoder Reranking"];

        Deterministic [label="Deterministic Generator"];
        Context [label="Evidence Context Builder"];
        LLM [label="Ollama - Llama 3.2"];

        Validator [label="Citation ID Validation"];
        Output [label="Scouting Report"];

        User -> API;
        API -> Router;

        Router -> Structured;
        Router -> BM25;
        Router -> Semantic;

        BM25 -> Fusion;
        Semantic -> Fusion;

        Structured -> Fusion [label="Filters"];

        Fusion -> Rerank;
        Rerank -> Context;
        Context -> LLM;

        Structured -> Deterministic;

        Deterministic -> Validator;
        LLM -> Validator;

        Validator -> Output;
    }
    """)

    st.subheader("Core technologies")

    st.table(pd.DataFrame({
        "Component": [
            "Keyword retrieval",
            "Semantic retrieval",
            "Vector storage",
            "Statistical retrieval",
            "Rank fusion",
            "Reranking",
            "Language model",
            "Backend",
            "Frontend"
        ],
        "Technology": [
            "BM25",
            "all-MiniLM-L6-v2",
            "Qdrant",
            "Pandas",
            "Reciprocal Rank Fusion",
            "Cross-Encoder MiniLM",
            "Llama 3.2 3B",
            "FastAPI",
            "Streamlit"
        ]
    }))

    st.subheader("Research objectives")

    st.write("""
    - Combine lexical and semantic retrieval.
    - Support mandatory statistical constraints.
    - Improve retrieval relevance through reranking.
    - Generate evidence-based scouting reports.
    - Reduce unnecessary language model inference.
    - Provide transparent source references.
    """)
