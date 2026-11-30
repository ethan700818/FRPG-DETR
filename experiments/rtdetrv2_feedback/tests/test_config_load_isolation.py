"""Different experimental arms must not inherit keys from prior loads."""
from src.core.yaml_utils import load_config


def test_yaml_loads_do_not_share_default_dictionary(tmp_path):
    first=tmp_path/'first.yml';second=tmp_path/'second.yml'
    first.write_text('point_only_flag: true\n',encoding='utf-8')
    second.write_text('native_only_flag: true\n',encoding='utf-8')
    a=load_config(str(first));b=load_config(str(second))
    assert 'point_only_flag' not in b
    assert 'native_only_flag' not in a
