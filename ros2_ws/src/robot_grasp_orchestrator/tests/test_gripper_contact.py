import struct
import pytest
from robot_grasp_orchestrator.gripper_contact import (
    CONTACT_FIELDS, CONTACT_POLICY, contact_configuration, contact_wait_timeout,
    require_contact_configuration,
)
from wsg_status_fixture import status


def test_slow_contact_has_bounded_full_travel_wait():
    config = contact_configuration(status())
    assert contact_wait_timeout(config) == 66.
    require_contact_configuration(status(), config)


@pytest.mark.parametrize('field', CONTACT_FIELDS)
@pytest.mark.parametrize('invalid', [None, True, float('nan'), float('inf'), 1e100])
def test_nonfinite_missing_boolean_or_out_of_range_rejected(field, invalid):
    with pytest.raises(ValueError):
        contact_configuration(status(**{field: invalid}))


@pytest.mark.parametrize('changes', [dict(closure_speed_m_sec=0.), dict(closure_speed_m_sec=-.001),
    dict(closure_speed_m_sec=.021), dict(contact_command_timeout_sec=14.),
    dict(contact_command_timeout_sec=121.), dict(maximum_pad_penetration_m=.00375),
    dict(ready=False), dict(contact_policy='legacy')])
def test_invalid_budget_or_contact_contract_rejected(changes):
    with pytest.raises(ValueError):
        contact_configuration(status(**changes))


def test_unset_penetration_never_authorizes_close():
    with pytest.raises(ValueError, match='PENETRATION'):
        contact_wait_timeout(contact_configuration(status(maximum_pad_penetration_m=-1.)))


def test_float_representation_equal_but_adjacent_setting_rejected():
    config = contact_configuration(status())
    require_contact_configuration(status(**config), config)
    bits = struct.unpack('>I', struct.pack('>f', .0008))[0]
    adjacent = struct.unpack('>f', struct.pack('>I', bits - 1))[0]
    with pytest.raises(ValueError, match='CHANGED'):
        require_contact_configuration(status(maximum_pad_penetration_m=adjacent), config)


@pytest.mark.parametrize('limit', [0., .0002, .0005, .0008])
def test_penetration_limits_up_to_point_eight_mm_are_accepted(limit):
    configured = contact_configuration(status(maximum_pad_penetration_m=limit))
    assert configured['maximum_pad_penetration_m'] == struct.unpack('<f', struct.pack('<f', limit))[0]


def test_next_float_above_point_eight_mm_is_rejected():
    bits = struct.unpack('>I', struct.pack('>f', .0008))[0]
    above = struct.unpack('>f', struct.pack('>I', bits + 1))[0]
    with pytest.raises(ValueError, match='PENETRATION_EXCEEDS_0_8_MM'):
        contact_configuration(status(maximum_pad_penetration_m=above))
