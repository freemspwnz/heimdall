from heimdall.infrastructure.agent.graph.nodes.answer import AnswerResult
from heimdall.infrastructure.agent.graph.nodes.diagnose import DiagnoseResult
from heimdall.infrastructure.agent.graph.nodes.diagnose.prompts import DIAGNOSE_SYSTEM
from heimdall.infrastructure.agent.graph.nodes.propose import ProposeResult
from heimdall.infrastructure.agent.graph.nodes.propose.prompts import PROPOSE_SYSTEM


def test_report_prompts_keep_status_guidance() -> None:
    for prompt in (DIAGNOSE_SYSTEM, PROPOSE_SYSTEM):
        assert "что сейчас" in prompt
        assert "должен сделать человек" not in prompt
    assert "только внутри action" in PROPOSE_SYSTEM


def test_report_field_descriptions_live_on_models() -> None:
    diagnose_report = (DiagnoseResult.model_fields["report"].description or "").lower()
    propose_report = (ProposeResult.model_fields["report"].description or "").lower()
    answer_report = (AnswerResult.model_fields["report"].description or "").lower()
    assert "состояние сервиса или хоста" in diagnose_report
    assert "одно-три предложения" in diagnose_report
    assert "состояние сервиса или хоста" in propose_report
    assert "одно-три предложения" in propose_report
    assert "одно-три предложения" in answer_report
