# tests/test_risk_manager.py
import pytest
import risk_manager as rm

def test_kelly_position_size_scales_with_confidence():
    size_low  = rm.kelly_position_size(portfolio=1000, confidence=0.60)
    size_high = rm.kelly_position_size(portfolio=1000, confidence=0.90)
    assert size_high > size_low

def test_kelly_position_size_capped_at_max():
    size = rm.kelly_position_size(portfolio=1000, confidence=1.0)
    import config
    assert size <= 1000 * config.MAX_POSITION_PCT

def test_check_stop_loss_triggers():
    assert rm.check_stop_loss(entry=100.0, current=97.0) is True

def test_check_stop_loss_does_not_trigger():
    assert rm.check_stop_loss(entry=100.0, current=99.0) is False

def test_check_take_profit_triggers():
    assert rm.check_take_profit(entry=100.0, current=105.0) is True

def test_check_take_profit_does_not_trigger():
    assert rm.check_take_profit(entry=100.0, current=102.0) is False

def test_circuit_breaker_triggers_on_loss():
    rm_state = rm.RiskState(starting_portfolio=1000.0)
    rm_state.record_loss(60.0)   # $60 loss = 6% > 5% limit
    assert rm_state.is_circuit_breaker_triggered() is True

def test_circuit_breaker_not_triggered_on_small_loss():
    rm_state = rm.RiskState(starting_portfolio=1000.0)
    rm_state.record_loss(30.0)   # $30 = 3% < 5% limit
    assert rm_state.is_circuit_breaker_triggered() is False
