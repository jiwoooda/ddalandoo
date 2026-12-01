"""결제 HITL 확인 게이트 회귀 테스트.

배송지 확인 → 결제수단 확인 → 비밀번호 입력의 각 단계는 사용자가 명시적으로
동의(intent="confirm")했을 때만 다음 단계로 넘어가야 하고, 비밀번호 단계는
4~6자리 숫자가 있을 때만 주문을 실행해야 한다. 이전에는 "아니요"나 "몰라"도
다음 단계로 진행되어 거절 발화로 주문이 실행됐다.
"""
import pytest
from langchain_core.messages import HumanMessage

from src.graph.router import route
from src.payment.node import _extract_password, payment_agent_node
from src.state.schema import get_default_shopping_state
from src.tools.mock_tools import mock_add_to_cart, mock_clear_cart

USER = "user_hitl_gate"
PRODUCT = {"product_name": "설향 딸기 500g", "price": 12900}


@pytest.fixture(autouse=True)
def _cart():
    mock_clear_cart(USER)
    mock_add_to_cart(USER, PRODUCT, 1, ["딸기"])
    yield
    mock_clear_cart(USER)


def make_state(pending_type: str, intent: str, text: str) -> dict:
    state = get_default_shopping_state(USER, "session_hitl")
    state.update(
        stage="payment_processing",
        intent=intent,
        confidence=0.9,
        selected_product=PRODUCT,
        keywords=["딸기"],
        quantity=1,
        address_text="서울 강남구 테헤란로 1",
        payment_idempotency_key="hitl-key",
        pending_action={"type": pending_type},
        messages=[HumanMessage(content=text, id="m-last")],
    )
    return state


def run(state: dict) -> dict:
    assert route(state) == "payment_agent"
    return payment_agent_node(state)


# ── 거절·비동의는 다음 단계로 넘어가지 않는다 ──

@pytest.mark.parametrize("intent,text", [("deny", "아니요 거기 아니에요"), ("buy", "우유도 사줘")])
def test_address_confirm_does_not_advance_without_consent(intent, text):
    out = run(make_state("address_confirm", intent, text))
    assert out["pending_action"]["type"] == "address_confirm"
    assert out["stage"] == "payment_processing"


def test_address_deny_asks_for_new_address():
    out = run(make_state("address_confirm", "deny", "아니요"))
    assert "새 주소" in out["pending_action"]["message"]


@pytest.mark.parametrize("intent,text", [("deny", "아니 카드 말고"), ("buy", "계란도")])
def test_payment_method_confirm_does_not_advance_without_consent(intent, text):
    out = run(make_state("payment_method_confirm", intent, text))
    assert out["pending_action"]["type"] == "payment_method_confirm"


@pytest.mark.parametrize("intent,text", [
    ("deny", "아니 잠깐만 다시 생각해볼게"),
    ("confirm", "몰라"),
    ("confirm", "12"),
])
def test_password_step_never_places_order_without_password(intent, text):
    out = run(make_state("payment_password", intent, text))
    assert out["stage"] == "payment_processing"
    assert out["pending_action"]["type"] == "payment_password"
    assert not out.get("order_id")


# ── 동의하면 정상 진행 ──

def test_address_confirm_advances_on_consent():
    out = run(make_state("address_confirm", "confirm", "네 맞아요"))
    assert out["pending_action"]["type"] == "payment_method_confirm"


def test_payment_method_confirm_advances_on_consent():
    out = run(make_state("payment_method_confirm", "confirm", "네 결제할게요"))
    assert out["pending_action"]["type"] == "payment_password"


@pytest.mark.parametrize("text", ["1234", "1 2 3 4", "일이삼사", "일이삼사요"])
def test_password_places_order_and_masks_input(text):
    out = run(make_state("payment_password", "confirm", text))
    assert out["stage"] == "completed"
    assert out["order_id"]
    masked = out["messages"]
    assert len(masked) == 1 and masked[0].id == "m-last"
    assert "1" not in masked[0].content and "일이" not in masked[0].content


# ── 비밀번호 추출 ──

@pytest.mark.parametrize("text,expected", [
    ("1234", "1234"), ("비밀번호는 123456이에요", "123456"), ("1 2 3 4", "1234"),
    ("일이삼사", "1234"), ("공공일일요", "0011"),
    ("몰라", None), ("12", None), ("1234567", None), ("이거요", None), ("", None),
])
def test_extract_password(text, expected):
    assert _extract_password(text) == expected
