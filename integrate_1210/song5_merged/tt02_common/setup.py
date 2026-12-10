from setuptools import setup

pkg = "tt02_common"
setup(
    name=pkg, version="0.0.1", packages=[pkg],
    data_files=[("share/ament_index/resource_index/packages", ["resource/" + pkg]),
                ("share/" + pkg, ["package.xml"])],
    install_requires=["setuptools"], zip_safe=True,
)
