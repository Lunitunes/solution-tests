from src.prefilter import passes_prefilter


def test_accepts_body_chunk_without_direct_community_keyword():
    text = (
        "Seeds are kept in a sack for several days before broadcasting them "
        "on the nursery bed with careful watering."
    )
    passes, failed = passes_prefilter(text)
    assert passes is True
    assert failed == []


def test_accepts_traditional_farming_methods():
    text = (
        "Traditional farming methods include seedbed preparation, transplanting, "
        "and irrigation management during the rice season."
    )
    passes, failed = passes_prefilter(text)
    assert passes is True
    assert failed == []


def test_accepts_cultivation_methods():
    text = (
        "Cultivation methods include applying water evenly and adjusting fertilizer "
        "based on soil fertility."
    )
    passes, failed = passes_prefilter(text)
    assert passes is True
    assert failed == []


def test_accepts_planting_methods():
    text = "Planting methods include spacing seedlings in lines across the prepared field."
    passes, failed = passes_prefilter(text)
    assert passes is True
    assert failed == []


def test_rejects_empty_text():
    passes, failed = passes_prefilter("   \n\t  ")
    assert passes is False
    assert failed == ["empty_or_unreadable_text"]


def test_rejects_references_heading():
    passes, failed = passes_prefilter("References BBS 1992. Bangladesh Census.")
    assert passes is False
    assert failed == ["references_section"]


def test_rejects_reference_continuation_after_heading():
    section_state = {}
    first_passes, first_failed = passes_prefilter(
        "References BBS 1992. Bangladesh Census.",
        section_state,
    )
    second_passes, second_failed = passes_prefilter(
        "Rashid H.E. 1991. Geography of Bangladesh. University Press Limited.",
        section_state,
    )

    assert first_passes is False
    assert first_failed == ["references_section"]
    assert second_passes is False
    assert second_failed == ["references_section"]


def test_rejects_bibliography_heading():
    passes, failed = passes_prefilter("Bibliography Burling, R. 1997. The Strong Women.")
    assert passes is False
    assert failed == ["bibliography_section"]


def test_rejects_works_cited_as_bibliography():
    passes, failed = passes_prefilter("Works cited Burling, R. 1997. The Strong Women.")
    assert passes is False
    assert failed == ["bibliography_section"]


def test_rejects_acknowledgements_heading():
    passes, failed = passes_prefilter("Acknowledgements The authors thank the funders.")
    assert passes is False
    assert failed == ["acknowledgements_section"]


def test_accepts_materials_and_methods_heading():
    text = (
        "Materials and Methods: Questionnaire responses were collected from "
        "40 respondents and statistical analysis was conducted."
    )
    passes, failed = passes_prefilter(text)
    assert passes is True
    assert failed == []


def test_accepts_methodology_heading():
    passes, failed = passes_prefilter("Methodology: Data were collected through interviews.")
    assert passes is True
    assert failed == []


def test_accepts_research_process_without_heading():
    text = (
        "Questionnaires were administered to respondents and statistical analysis "
        "was conducted using SPSS."
    )
    passes, failed = passes_prefilter(text)
    assert passes is True
    assert failed == []


def test_methodology_heading_does_not_create_rejecting_section_state():
    section_state = {}
    passes_prefilter("Materials and Methods: questionnaire survey.", section_state)
    passes, failed = passes_prefilter(
        "Results and Discussion Garo households prepare seedbeds before planting.",
        section_state,
    )
    assert passes is True
    assert failed == []


def test_rejects_author_affiliation_metadata():
    text = (
        "M. S. Uddin, Department of Forestry, Shahjalal University of Science "
        "and Technology, Sylhet, Bangladesh."
    )
    passes, failed = passes_prefilter(text)
    assert passes is False
    assert failed == ["author_affiliation_or_metadata"]


def test_does_not_treat_forest_department_body_text_as_author_metadata():
    text = (
        "The former two are associated with their own knowledge and activities "
        "and the later is associated with forest department of Bangladesh. Plain "
        "land agriculture uses rain fed crops, seedbeds, watering, and drainage "
        "practices for rice cultivation in the monsoon season."
    )
    passes, failed = passes_prefilter(text)
    assert passes is True
    assert failed == []


def test_does_not_reject_abstract_only_because_it_has_affiliations():
    text = (
        "Department of Forestry, University of Example. Abstract: This article "
        "explores traditional farming knowledge."
    )
    passes, failed = passes_prefilter(text)
    assert passes is True
    assert failed == []
