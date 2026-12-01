"""
cart_shopping 결제 진입 guard 테스트.

selected_product가 비어 있는 상태에서 "0원" 결제 안내가 생성되지 않도록 검증한다.
"""
import pytest

from src.payment.node import payment_agent_node
from src.state.schema import get_default_shopping_state
from src.tools.mock_tools import mock_add_to_cart, mock_clear_cart, mock_get_default_address

TOFU = {"product_name": "[제주살림] 제주전통 마른두부 270g", "price": 7490}


@pytest.fixture(autouse=True)
def _isolated_cart():
    # mock 장바구니는 모듈 전역이라 다른 테스트의 잔여 상품이 섞이지 않게 비운다.
    mock_clear_cart("user_test")
    yield
    mock_clear_cart("user_test")


def make_state(**overrides) -> dict:
    state = get_default_shopping_state("user_test", "session_test")
    state.update(overrides)
    return state


def test_cart_payment_uses_existing_single_cart_item_when_selected_product_missing():
    """what_to_buy 이후 결제할래 → selected_product가 없어도 기존 cart 기준 점검 안내."""
    mock_add_to_cart("user_test", TOFU, 1, ["두부"])
    state = make_state(
        stage="cart_shopping",
        intent="confirm",
        selected_product=None,
        quantity=1,
        keywords=[],
        cart_items=[
            {
                "product_name": "[제주살림] 제주전통 마른두부 270g",
                "price": 7490,
                "quantity": 1,
                "total": 7490,
                "keywords": ["두부"],
            }
        ],
        pending_action={"type": "what_to_buy"},
    )

    result = payment_agent_node(state)

    # 장바구니 결제는 먼저 cart_review(최종 점검)를 거친다.
    assert result["pending_action"]["type"] == "cart_review"
    assert "7,490원" in result["pending_action"]["message"]
    assert "총 0원" not in result["pending_action"]["message"]


def test_cart_payment_without_product_or_cart_does_not_create_zero_won_precheck():
    """상품도 장바구니도 없으면 payment_precheck 대신 상품 질문으로 되돌린다."""
    state = make_state(
        stage="cart_shopping",
        intent="confirm",
        selected_product=None,
        quantity=1,
        keywords=["찌개 두부"],
        cart_items=[],
        pending_action={"type": "what_to_buy"},
    )

    result = payment_agent_node(state)

    assert result["stage"] == "cart_shopping"
    assert result["pending_action"]["type"] == "what_to_buy"
    assert "총 0원" not in result["pending_action"]["message"]


def test_payment_method_confirm_requires_default_address():
    """기본 배송지가 없으면 빈 주소 확인 문장을 만들지 않는다."""
    user_id = "user_without_address"
    assert not mock_get_default_address(user_id)
    state = make_state(
        user_id=user_id,
        stage="payment_processing",
        intent="confirm",
        selected_product={"product_name": "두부", "price": 3000},
        quantity=1,
        pending_action={"type": "payment_method_confirm"},
    )

    result = payment_agent_node(state)

    assert result["pending_action"]["type"] == "address_required"
    assert result["error"] == "address_required"
    assert "로 보낼게요" not in result["pending_action"]["message"]
