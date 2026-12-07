from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st


st.set_page_config(
    page_title="SalaryScope | Employee salary insights",
    page_icon=":material/insights:",
    layout="wide",
)


@st.cache_resource
def load_model_bundle():
    return joblib.load(Path(__file__).with_name("salary_model.pkl"))


saved_data = load_model_bundle()
model = saved_data["model"]
encoder = saved_data["encoder"]
education_order = saved_data["education_order"]
categorical_columns = saved_data["categorical_columns"]


def predict_salary(profile):
    frame = pd.DataFrame([profile])
    encoded = encoder.transform(frame[categorical_columns])
    numeric = frame[
        ["experience_years", "education_level", "skills_count", "certifications"]
    ].values
    features = np.concatenate([numeric, encoded], axis=1)
    return float(model.predict(features)[0])


def choose_page(page):
    st.session_state.app_page = page


def salary_chart(data, x_column, *, chart_type="bar", smooth=False, chart_color="#0F9D88"):
    series = {
        "type": chart_type,
        "encode": {"x": x_column, "y": "estimated_salary"},
    }
    if chart_type == "line":
        series.update(
            {
                "smooth": smooth,
                "showSymbol": False,
                "lineStyle": {"width": 3, "color": chart_color},
                "areaStyle": {"opacity": 0.12, "color": chart_color},
            }
        )
    else:
        series.update(
            {
                "barMaxWidth": 42,
                "showBackground": True,
                "backgroundStyle": {"opacity": 0.08},
                "itemStyle": {
                    "color": chart_color,
                    "borderRadius": [7, 7, 0, 0],
                },
            }
        )

    st.echarts_chart(
        {
            "animationDuration": 750,
            "animationDurationUpdate": 550,
            "animationEasingUpdate": "cubicOut",
            "tooltip": {"trigger": "axis", "valueFormatter": "dollar"},
            "grid": {
                "left": 12,
                "right": 20,
                "top": 24,
                "bottom": 24,
                "containLabel": True,
            },
            "dataset": {"source": data},
            "xAxis": {"type": "category", "boundaryGap": chart_type != "line"},
            "yAxis": {"type": "value", "axisLabel": {"formatter": "${value}"}},
            "series": [series],
        },
        alt="Model-estimated salary comparison",
    )


def profile_comparison(profile, field, values, labels=None):
    labels = labels or [str(value) for value in values]
    rows = []
    for value, label in zip(values, labels):
        alternative = {**profile, field: value}
        rows.append(
            {"option": label, "estimated_salary": predict_salary(alternative)}
        )
    return pd.DataFrame(rows)


def assistant_reply(question, profile, estimate):
    text = question.lower()

    if "experience" in text or "years" in text:
        future_profile = {
            **profile,
            "experience_years": min(profile["experience_years"] + 5, 20),
        }
        future_estimate = predict_salary(future_profile)
        delta = future_estimate - estimate
        return (
            f"Keeping the rest of your profile the same, the model estimates "
            f"${future_estimate:,.0f} at {future_profile['experience_years']} years "
            f"of experience. That is a change of ${delta:,.0f} from your current estimate."
        )

    if "skill" in text:
        max_skills = {**profile, "skills_count": 19}
        scenario = predict_salary(max_skills)
        return (
            f"With the model's maximum skills input of 19, your estimate becomes "
            f"${scenario:,.0f} (a change of ${scenario - estimate:,.0f}). "
            "This is a what-if result, not a guarantee that adding skills causes that increase."
        )

    if "certif" in text:
        max_certs = {**profile, "certifications": 5}
        scenario = predict_salary(max_certs)
        return (
            f"At 5 certifications, the model estimates ${scenario:,.0f}, "
            f"a change of ${scenario - estimate:,.0f} for this profile."
        )

    if "education" in text or "degree" in text:
        highest_education = max(education_order, key=education_order.get)
        scenario = predict_salary(
            {**profile, "education_level": education_order[highest_education]}
        )
        return (
            f"Using {highest_education} as the education scenario, the model estimates "
            f"${scenario:,.0f}, a change of ${scenario - estimate:,.0f}."
        )

    if "remote" in text or "work setup" in text:
        options = encoder.categories_[4].tolist()
        data = profile_comparison(profile, "remote_work", options)
        best = data.loc[data["estimated_salary"].idxmax()]
        return (
            f"Across the available work arrangements, {best['option']} has the highest "
            f"estimate for this profile at ${best['estimated_salary']:,.0f}. "
            "The model's comparison is an association, not proof that work arrangement causes the difference."
        )

    return (
        f"Your current model estimate is ${estimate:,.0f} for "
        f"{profile['job_title']} with {profile['experience_years']} years of experience. "
        "Ask me to explore experience, education, skills, certifications, or remote work "
        "to see a model-based what-if scenario."
    )


@st.dialog("Build your salary profile", width="large")
def salary_profile_dialog():
    st.caption("A few details help us create your personalized estimate.")
    with st.form("salary_profile_dialog_form", border=True):
        st.subheader(":material/badge: Role and experience")
        role_col, experience_col = st.columns(2)
        with role_col:
            job_title = st.selectbox("Job title", encoder.categories_[0].tolist())
        with experience_col:
            experience = st.slider(
                "Experience", min_value=0, max_value=20, value=5, format="%d years"
            )

        industry_col, education_col = st.columns(2)
        with industry_col:
            industry = st.selectbox("Industry", encoder.categories_[1].tolist())
        with education_col:
            education = st.selectbox("Education level", list(education_order.keys()))

        st.subheader(":material/work: Work details")
        size_col, location_col, remote_col = st.columns(3)
        with size_col:
            company_size = st.selectbox("Company size", encoder.categories_[2].tolist())
        with location_col:
            location = st.selectbox("Location", encoder.categories_[3].tolist())
        with remote_col:
            remote_work = st.selectbox("Remote work", encoder.categories_[4].tolist())

        st.subheader(":material/stars: Skills and credentials")
        skills_col, certification_col = st.columns(2)
        with skills_col:
            skills = st.slider("Skills count", min_value=1, max_value=19, value=10)
        with certification_col:
            certifications = st.slider("Certifications", min_value=0, max_value=5, value=2)

        submitted = st.form_submit_button(
            "Reveal my estimate :material/auto_awesome:",
            type="primary",
            width="stretch",
        )

    if submitted:
        profile = {
            "job_title": job_title,
            "experience_years": experience,
            "education_level": education_order[education],
            "skills_count": skills,
            "industry": industry,
            "company_size": company_size,
            "location": location,
            "remote_work": remote_work,
            "certifications": certifications,
        }
        estimate = predict_salary(profile)
        st.session_state.salary_result = {"profile": profile, "estimate": estimate}
        st.session_state.assistant_messages = []
        st.write("")
        with st.container(border=True):
            st.write(":green-badge[:material/check_circle: YOUR ESTIMATE IS READY]")
            st.metric("Estimated annual salary", f"${estimate:,.0f}")
            st.caption("Use this as a planning estimate, not a guaranteed offer.")


st.markdown("### :material/auto_awesome: SalaryScope")
st.caption("A clearer way to explore your salary estimate")
st.segmented_control(
    "Dashboard section",
    ["Welcome", "Salary predictor", "Insights & graphs", "AI assistant"],
    default="Welcome",
    key="app_page",
    label_visibility="collapsed",
)
page = st.session_state.app_page


if page == "Welcome":
    hero_col, journey_col = st.columns([1.55, 1], gap="large")
    with hero_col:
        st.html(
            """
            <style>
              .salary-hero {
                min-height: 340px;
                padding: 2.2rem 2.3rem;
                border: 1px solid rgba(213, 177, 111, .34);
                border-radius: 24px;
                color: #F6F1E7;
                background:
                  radial-gradient(ellipse at 84% 18%, rgba(213,177,111,.22), transparent 32%),
                  linear-gradient(135deg, #111923 0%, #1B2734 56%, #263345 100%);
                box-shadow: 0 24px 60px rgba(8, 14, 22, .22);
                overflow: hidden;
              }
              .salary-hero .eyebrow {
                color: #E7CA8D;
                letter-spacing: .18em;
                font: 600 .72rem/1.4 sans-serif;
                text-transform: uppercase;
                margin-bottom: 2rem;
              }
              .salary-hero h1 {
                color: #FBF7EE;
                font: 500 clamp(2.1rem, 4vw, 3.4rem)/1.06 Georgia, serif;
                letter-spacing: -.035em;
                margin: 0 0 1rem;
                max-width: 12ch;
              }
              .salary-hero h1 span { color: #E7CA8D; }
              .salary-hero p {
                color: #D2D8DE;
                font: 400 1rem/1.7 sans-serif;
                max-width: 48ch;
                margin: 0;
              }
              .salary-hero .hero-mark {
                display: inline-flex;
                align-items: center;
                gap: .55rem;
                border: 1px solid rgba(231,202,141,.4);
                border-radius: 999px;
                color: #F4E4BB;
                padding: .42rem .78rem;
                margin-top: 1.8rem;
                font: 500 .78rem/1 sans-serif;
              }
              .salary-hero .hero-mark i {
                width: .45rem; height: .45rem; border-radius: 50%;
                background: #D5B16F; box-shadow: 0 0 14px #D5B16F;
                animation: salary-pulse 2.2s ease-in-out infinite;
              }
              @keyframes salary-pulse {
                0%, 100% { opacity: .65; transform: scale(.88); }
                50% { opacity: 1; transform: scale(1.16); }
              }
            </style>
            <section class="salary-hero">
              <div class="eyebrow">A more considered career move</div>
              <h1>Know your worth.<br><span>Move with confidence.</span></h1>
              <p>Build your profile, reveal a personalized estimate, then explore the details behind it.</p>
              <div class="hero-mark"><i></i> Your salary outlook, made personal</div>
            </section>
            """,
        )
        st.write("")
        if st.button(
            "Get my salary estimate  :material/arrow_forward:",
            type="primary",
            width="stretch",
            key="welcome_open_dialog",
        ):
            salary_profile_dialog()

    with journey_col:
        st.write("")
        st.write("")
        with st.container(border=True):
            st.write(":material/auto_awesome:  **YOUR PRIVATE SALARY STUDIO**")
            st.subheader("Three simple steps")
            st.markdown(":material/person_outline:  **01 · Build your profile**")
            st.caption("Add your role, experience, education, and skills.")
            st.markdown(":material/insights:  **02 · Reveal your estimate**")
            st.caption("Your saved prediction model calculates a tailored outlook.")
            st.markdown(":material/query_stats:  **03 · Explore what changes**")
            st.caption("Compare experience, education, work setup, and credentials.")
            st.divider()
            st.caption("Thoughtful, private, and ready when you are.")

    if "salary_result" in st.session_state:
        st.write("")
        result = st.session_state.salary_result
        with st.container(border=True, horizontal=True, vertical_alignment="center"):
            st.metric("Your latest estimate", f"${result['estimate']:,.0f}")
            st.button(
                "Open my insights :material/arrow_forward:",
                on_click=choose_page,
                args=("Insights & graphs",),
                key="welcome_view_insights",
            )


elif page == "Salary predictor":
    st.title("Your salary, in focus")
    st.write("Open the guided profile pop-up to enter your details and reveal your estimate.")
    if st.button(
        "Open my profile  :material/arrow_forward:",
        type="primary",
        key="predictor_open_dialog",
    ):
        salary_profile_dialog()

    if "salary_result" in st.session_state:
        result = st.session_state.salary_result
        profile = result["profile"]
        with st.container(border=True):
            st.write(":green-badge[:material/check_circle: PREDICTION READY]")
            st.subheader("Your estimated salary")
            st.metric("Annual salary estimate", f"${result['estimate']:,.0f}")
            st.caption(
                f"{profile['job_title']} | {profile['experience_years']} years experience | "
                f"{profile['location']}"
            )
            st.caption("This is a model estimate, not a salary offer or guarantee.")
        st.button(
            "Explore my graphs :material/arrow_forward:",
            on_click=choose_page,
            args=("Insights & graphs",),
            key="open_insights",
        )


elif page == "Insights & graphs":
    st.title(":material/monitoring: Salary insights")
    if "salary_result" not in st.session_state:
        st.info("Start with a profile to unlock your personalized graphs.")
        st.button(
            "Build my profile",
            type="primary",
            on_click=choose_page,
            args=("Salary predictor",),
        )
    else:
        result = st.session_state.salary_result
        profile = result["profile"]
        estimate = result["estimate"]

        metric_cols = st.columns(4)
        metric_cols[0].metric("Estimated salary", f"${estimate:,.0f}", border=True)
        metric_cols[1].metric("Experience", f"{profile['experience_years']} years", border=True)
        metric_cols[2].metric("Skills", str(profile["skills_count"]), border=True)
        metric_cols[3].metric("Certifications", str(profile["certifications"]), border=True)
        st.caption(
            "The charts show what the saved model estimates when one profile detail changes. "
            "They do not show historical payroll data."
        )
        chart_palette = st.segmented_control(
            "Choose a chart accent",
            ["Champagne", "Sapphire", "Emerald", "Burgundy"],
            default="Champagne",
            key="chart_palette",
        )
        chart_colors = {
            "Champagne": "#D5B16F",
            "Sapphire": "#79A8D2",
            "Emerald": "#9EB58A",
            "Burgundy": "#D88B72",
        }
        chart_color = chart_colors[chart_palette]

        experience_data = pd.DataFrame(
            [
                {
                    "years": str(years),
                    "estimated_salary": predict_salary(
                        {**profile, "experience_years": years}
                    ),
                }
                for years in range(21)
            ]
        )
        comparison_tabs = st.tabs(
            ["Experience outlook", "Profile comparisons", "Skills & credentials"]
        )
        with comparison_tabs[0]:
            with st.container(border=True):
                st.subheader("How the estimate changes with experience")
                salary_chart(
                    experience_data,
                    "years",
                    chart_type="line",
                    smooth=True,
                    chart_color=chart_color,
                )
        with comparison_tabs[1]:
            dimension = st.segmented_control(
                "Compare profile detail",
                ["Education", "Remote work", "Company size"],
                default="Education",
                key="comparison_dimension",
            )
            if dimension == "Remote work":
                data = profile_comparison(
                    profile, "remote_work", encoder.categories_[4].tolist()
                )
            elif dimension == "Company size":
                data = profile_comparison(
                    profile, "company_size", encoder.categories_[2].tolist()
                )
            else:
                levels = list(education_order.keys())
                data = profile_comparison(
                    profile,
                    "education_level",
                    [education_order[level] for level in levels],
                    labels=levels,
                )
            with st.container(border=True):
                st.subheader(f"Estimate by {dimension.lower()}")
                salary_chart(data, "option", chart_color=chart_color)
        with comparison_tabs[2]:
            skill_data = profile_comparison(
                profile, "skills_count", list(range(1, 20))
            )
            skill_data["skills"] = skill_data["option"]
            skill_data["skills"] = skill_data["skills"].astype(str)
            cert_data = profile_comparison(
                profile, "certifications", list(range(6))
            )
            cert_data["certifications"] = cert_data["option"].astype(str)
            skill_col, cert_col = st.columns(2)
            with skill_col:
                with st.container(border=True):
                    st.subheader("Skills scenario")
                    salary_chart(
                        skill_data,
                        "skills",
                        chart_type="line",
                        smooth=True,
                        chart_color=chart_color,
                    )
            with cert_col:
                with st.container(border=True):
                    st.subheader("Certification scenario")
                    salary_chart(
                        cert_data, "certifications", chart_color=chart_color
                    )


else:
    st.title(":material/robot_2: AI salary assistant")
    if "salary_result" not in st.session_state:
        st.info("Create a salary profile first so the assistant can explore your estimate.")
        st.button(
            "Build my profile",
            type="primary",
            on_click=choose_page,
            args=("Salary predictor",),
        )
    else:
        result = st.session_state.salary_result
        profile = result["profile"]
        estimate = result["estimate"]
        st.caption(
            "Ask about experience, education, skills, certifications, or remote work. "
            "Answers use your profile and the saved salary model."
        )
        st.info(
            "This local assistant provides model-based what-if answers. It does not connect "
            "to an external generative AI service.",
            icon=":material/verified_user:",
        )

        if "assistant_messages" not in st.session_state:
            st.session_state.assistant_messages = []
        for message in st.session_state.assistant_messages:
            with st.chat_message(message["role"]):
                st.write(message["content"])

        prompt = st.chat_input("Ask about your salary estimate")
        if not st.session_state.assistant_messages:
            suggestions = st.pills(
                "Try asking",
                [
                    "What if I had 5 more years of experience?",
                    "How do more skills change my estimate?",
                    "Compare remote work options",
                ],
                label_visibility="collapsed",
            )
            if suggestions:
                prompt = suggestions

        if prompt:
            response = assistant_reply(prompt, profile, estimate)
            st.session_state.assistant_messages.extend(
                [
                    {"role": "user", "content": prompt},
                    {"role": "assistant", "content": response},
                ]
            )
            st.rerun()
