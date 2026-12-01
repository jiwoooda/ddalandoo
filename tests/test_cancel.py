"""
Cancel / Interrupt 기능 unit tests.
LLM·Playwright 없이 순수 로직만 검증.

커버리지:
  1. cancel_node — 메시지·state 리셋
  2. router.route() — 모든 stage에서 cancel → "cancel"
  3. webview_tool — request_cancel / _check_cancel / _clear_cancel
"""
import importlib.util
import threading

import pytest
from src.state.schema import get_default_shopping_state
from src.agents.nodes import cancel_confirmation_node, cancel_node, respond_node
from src.graph.router import route
from src.tools.mock_tools import mock_add_to_cart, mock_clear_cart, mock_get_cart


# ──────────────────────────────────────────────
# Helpers
# ──────────────────────────────────────────────

def make_state(**overrides) -> dict:
    state = get_default_shopping_state("user_test", "session_test")
    state.update(overrides)
    return state


MOCK_PRODUCT = {
    "product_name": "설향 딸기 500g",
    "price": 12900,
    "platform": "kurly",
    "product_url": "https://www.kurly.com/goods/1234",
}


# ══════════════════════════════════════════════
# 1. cancel_node
# ══════════════════════════════════════════════

class TestCancelNode:
    def test_no_cart_message(self):
        """빈 장바구니에서도 구매 포기 정책을 일관되게 안내한다."""
        state = make_state(stage="product_confirming", cart_items=[])
        result = cancel_node(state)
        assert "장바구니를 모두 비웠어요" in result["pending_action"]["message"]
        assert result["cart_items"] == []

    def test_with_cart_clears_state_and_storage(self):
        """구매 포기 시 graph state와 장바구니 저장소를 함께 비운다."""
        mock_clear_cart("user_test")
        mock_add_to_cart("user_test", MOCK_PRODUCT, 1)
        state = make_state(
            stage="payment_processing",
            cart_items=[{"product_name": "딸기", "price": 12900, "quantity": 1, "total": 12900}],
        )
        result = cancel_node(state)
        assert result["cart_items"] == []
        assert mock_get_cart("user_test") == []
        assert "장바구니를 모두 비웠어요" in result["pending_action"]["message"]

    def test_stage_reset_to_idle(self):
        """stage가 idle로 리셋되어야 한다."""
        state = make_state(stage="payment_processing")
        result = cancel_node(state)
        assert result["stage"] == "idle"

    def test_search_state_cleared(self):
        """검색 관련 state가 모두 초기화되어야 한다."""
        state = make_state(
            stage="product_confirming",
            keywords=["딸기"],
            search_results=[{"product_name": "딸기"}],
            scored_products=[{"product_name": "딸기"}],
            recommended_products=[{"product_name": "딸기"}],
            selected_product=MOCK_PRODUCT,
            product_url="https://www.kurly.com/goods/1234",
            quantity=2,
            reorder_resolution={"resolution_type": "resolved"},
        )
        result = cancel_node(state)
        assert result["keywords"] == []
        assert result["search_results"] == []
        assert result["scored_products"] == []
        assert result["recommended_products"] == []
        assert result["selected_product"] is None
        assert result["product_url"] is None
        assert result["quantity"] is None
        assert result["reorder_resolution"] is None

    def test_intent_cleared(self):
        state = make_state(intent="confirm", stage="payment_processing")
        result = cancel_node(state)
        assert result["intent"] is None

    def test_error_cleared(self):
        state = make_state(stage="product_confirming", error="some_error")
        result = cancel_node(state)
        assert result["error"] is None

    def test_last_agent_set(self):
        state = make_state(stage="searching")
        result = cancel_node(state)
        assert result["last_agent"] == "cancel"


# ══════════════════════════════════════════════
# 2. router — cancel은 stage 무관하게 "cancel"
# ══════════════════════════════════════════════

class TestRouterCancel:
    STAGES = ["idle", "searching", "product_confirming", "cart_shopping", "payment_processing"]

    @pytest.mark.parametrize("stage", STAGES)
    def test_cancel_always_routes_to_confirmation(self, stage):
        state = make_state(intent="cancel", stage=stage, confidence=0.9, needs_clarification=False)
        assert route(state) == "cancel_confirmation", f"stage={stage}에서 cancel 확인을 먼저 해야 함"

    def test_confirmed_cancel_routes_to_destructive_node(self):
        state = make_state(
            intent="confirm",
            pending_action={"type": "cancel_confirm", "message": "확인"},
            confidence=0.9,
            needs_clarification=False,
        )
        assert route(state) == "cancel"

    def test_declined_cancel_routes_without_deleting(self):
        state = make_state(
            intent="deny",
            pending_action={"type": "cancel_confirm", "message": "확인"},
            confidence=0.9,
            needs_clarification=False,
        )
        assert route(state) == "cancel_confirmation"

    def test_cancel_not_end(self):
        """예전 동작(end) 회귀 방지."""
        state = make_state(intent="cancel", stage="idle", confidence=0.9, needs_clarification=False)
        assert route(state) != "end"

    def test_cancel_not_interrupt_payment(self):
        """예전 동작(interrupt_payment) 회귀 방지."""
        state = make_state(intent="cancel", stage="payment_processing", confidence=0.9, needs_clarification=False)
        assert route(state) != "interrupt_payment"


class TestCancelConfirmation:
    def test_request_confirmation_does_not_clear_cart(self):
        mock_clear_cart("user_test")
        mock_add_to_cart("user_test", MOCK_PRODUCT, 1)
        state = make_state(intent="cancel", cart_items=[{"product_name": "딸기"}])
        result = cancel_confirmation_node(state)
        assert result["pending_action"]["type"] == "cancel_confirm"
        assert "정말 중단하시겠어요" in result["pending_action"]["message"]
        assert len(mock_get_cart("user_test")) == 1

    def test_decline_keeps_cart_and_clears_confirmation(self):
        mock_clear_cart("user_test")
        mock_add_to_cart("user_test", MOCK_PRODUCT, 1)
        state = make_state(intent="deny", cart_items=[{"product_name": "딸기"}])
        update = cancel_confirmation_node(state)
        merged = {**state, **update}
        response = respond_node(merged)
        assert response["pending_action"] is None
        assert "계속할게요" in response["messages"][0]["content"]
        assert len(mock_get_cart("user_test")) == 1


# ══════════════════════════════════════════════
# 3. webview_tool 취소 이벤트 메커니즘
# ══════════════════════════════════════════════

@pytest.mark.skipif(
    importlib.util.find_spec("playwright") is None,
    reason="webview_tool은 playwright가 설치된 환경에서만 import 가능",
)
class TestWebviewCancelMechanism:
    def setup_method(self):
        from src.tools.webview_tool import _clear_cancel
        _clear_cancel()

    def test_request_cancel_sets_event(self):
        from src.tools import webview_tool
        webview_tool.request_cancel()
        assert webview_tool._cancel_event.is_set()

    def test_clear_cancel_resets_event(self):
        from src.tools import webview_tool
        webview_tool.request_cancel()
        webview_tool._clear_cancel()
        assert not webview_tool._cancel_event.is_set()

    def test_check_cancel_raises_when_set(self):
        from src.tools.webview_tool import request_cancel, _check_cancel, WebviewCancelledError
        request_cancel()
        with pytest.raises(WebviewCancelledError):
            _check_cancel()

    def test_check_cancel_no_raise_when_clear(self):
        from src.tools.webview_tool import _check_cancel, _clear_cancel
        _clear_cancel()
        _check_cancel()  # 예외 없이 통과해야 함

    def test_cancel_event_is_thread_safe(self):
        """다른 스레드에서 request_cancel()해도 메인 스레드에서 감지된다."""
        from src.tools.webview_tool import request_cancel, _check_cancel, _clear_cancel, WebviewCancelledError
        _clear_cancel()

        def cancel_from_thread():
            import time
            time.sleep(0.05)
            request_cancel()

        t = threading.Thread(target=cancel_from_thread)
        t.start()
        t.join()

        with pytest.raises(WebviewCancelledError):
            _check_cancel()
