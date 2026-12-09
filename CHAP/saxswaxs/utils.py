# System modules
import numpy as np

# Local modules
from CHAP.runner import set_logger

def dict_to_nexus(tree, logger=None):
    """Create a
    `NXgroup <https://nexpy.github.io/nexpy/treeapi.html#nexusformat.nexus.tree.NXgroup>`__
    object based on a dictionary representing a tree of groups and
    arrays.

    :param tree: Nested dictionary representing a tree of groups and
        arrays.
    :type tree: dict[str, Any]
    :return: NeXus style object corresponding to the contents of
        `tree`.
    :rtype: nexusformat.nexus.NXgroup
    """
    def create_nexus_object(node, *args, **kwargs):
        """Create and return a NeXus style object matching the node's
        definition.

        :param node: Tree group or dataset.
        :type node: dict[str, Any]
        :return: NeXus style object matching the `node`'s definition.
        :rtype: nexusformat.nexus.NXgroup
        """
        # Third party modules
        import nexusformat.nexus as nx

        attrs = node.get('attributes', {})
        attrs.pop('__nxlinks__', None)
        nxclass_string = attrs.pop('NX_class', None)
        if nxclass_string is None:
            nxclass_string = 'NXroot' if 'root' in node else 'NXgroup'
        try:
            nxclass = getattr(nx, nxclass_string)
        except AttributeError:
            raise ValueError(f'Invalid NeXus class string ({nxclass_string})')
        return nxclass(attrs=attrs if attrs else None, *args, **kwargs)

    def create_nxlink(group, link_name, link_target):
        """Create an NXlinkfield or NXlink in `group` for `link_name`.

        Uses NXlinkfield when the target resolves to an NXfield, and
        NXlink otherwise (including for external-file links and when the
        target cannot be resolved yet).

        :param group: Parent NeXus group to add the link to.
        :type group: nexusformat.nexus.NXgroup
        :param link_name: Name of the link within `group`.
        :type link_name: str
        :param link_target: Target path string (internal link) or dict
            with ``'target'`` and ``'file'`` keys (external link).
        :type link_target: str or dict
        """
        # Third party modules
        from nexusformat.nexus import NXfield, NXlink, NXlinkfield

        if logger is not None:
            logger.debug(
                f'Adding link {link_name} -> {link_target} to {group}')
        if isinstance(link_target, dict):
            # External-file link
            group[link_name] = NXlink(
                link_target['target'], file=link_target['file'])
        else:
            # Internal link: determine type from the resolved target
            try:
                target_obj = group.nxroot[link_target]
                if isinstance(target_obj, (NXfield, NXlinkfield)):
                    group[link_name] = NXlinkfield(link_target)
                else:
                    group[link_name] = NXlink(link_target)
            except Exception:
                # Target not reachable yet (or root is not NXroot);
                # fall back to a generic NXlink.
                group[link_name] = NXlink(link_target)

    def create_group_or_dataset(node, parent):
        """Create all 'children' objects of a node under its parent.

        :param node: Child tree group or dataset.
        :type node: dict[str, Any]
        :param parent: Parent tree group.
        :type parent: nexusformat.nexus.NXgroup
        """
        # Third party modules
        from nexusformat.nexus import NXfield

        # Set attributes if present, skipping internal structural keys
        # that were already consumed by create_nexus_object or will be
        # handled as NXlinks below.
        if 'attributes' in node:
            for key, value in node['attributes'].items():
                if key not in ('__nxlinks__', 'NX_class'):
                    parent.attrs[key] = value
        # Create children (groups or datasets)
        for name, child in node.get('children', {}).items():
            # Read link metadata BEFORE create_nexus_object mutates
            # child['attributes'] by popping NX_class / __nxlinks__.
            child_nx_class = child.get('attributes', {}).get('NX_class')
            child_nxlinks = dict(
                child.get('attributes', {}).get('__nxlinks__', {}))

            if child_nx_class == 'NXlink':
                # Inline link definition: create the link directly.
                target = child.get('attributes', {}).get('target')
                if target is not None:
                    create_nxlink(parent, name, target)
            elif 'shape' in child or 'data' in child:
                # It's a dataset
                if logger is not None:
                    logger.debug(f'Adding dataset {name} to {parent}')
                attrs = child.pop('attributes', {})
                value = child.pop('data', None)
                if 'NX_class' in attrs:
                    assert attrs.pop('NX_class') == 'NXfield'
                if 'fill_value' in child:
                    child['fillvalue'] = child.pop('fill_value')
                parent[name] = NXfield(
                    value=value, name=name, attrs=attrs, **child
                )
                field = parent[name]
            else:
                # It's a group
                if logger is not None:
                    logger.debug(f'Adding group {name} to {parent}')
                nxs_object = create_nexus_object(child, name=name)
                parent[name] = nxs_object
                create_group_or_dataset(child, parent[name])
                # Create NXlinks declared in this child group's
                # __nxlinks__ attribute.  Done after the recursive call
                # so that sibling targets are already built.
                for link_name, link_target in child_nxlinks.items():
                    create_nxlink(parent[name], link_name, link_target)

    # Capture any root-level __nxlinks__ before create_nexus_object
    # removes the key from the dict.
    root_nxlinks = dict(tree.get('attributes', {}).get('__nxlinks__', {}))
    results = create_nexus_object(tree)
    create_group_or_dataset(tree, results)
    for link_name, link_target in root_nxlinks.items():
        create_nxlink(results, link_name, link_target)
    return results

def dict_to_zarr(tree, logger=None):
    """Create a
    `Zarr group <https://zarr.readthedocs.io/en/stable/api/zarr/group/#zarr.Group>`__
    object based on a dictionary representing a tree of groups and
    arrays.

    :param tree: Nested dictionary representing a tree of groups and
        arrays.
    :type tree: dict[str, Any]
    :return: Zarr group corresponding to the contents of `tree`.
    :rtype: zarr.Group
    """
    # Third party modules
    # pylint: disable=import-error
    import zarr
    from zarr.storage import MemoryStore

    def create_group_or_dataset(node, parent, indent=0):
        """Create all 'children' objects of a node under its parent.

        :param node: Child tree group or dataset.
        :type node: dict[str, Any]
        :param parent: Parent tree group.
        :type parent: zarr.Group
        :param indent: Indentation level, defaults to 0.
        :type indent: int, optional
        """
        # Set attributes if present
        if 'attributes' in node:
            for key, value in node['attributes'].items():
                parent.attrs[key] = value
        # Create children (groups or datasets)
        if 'children' in node:
            for name, child in node['children'].items():
                if 'data' in child or 'shape' in child or 'dtype' in child:
                    # It's a dataset with values specified
                    if logger is not None:
                        logger.debug(f'Adding dset: {name}')
                    if 'data' in child:
                        if isinstance(child['data'], str):
                            child['data'] = np.array(
                                child['data'], dtype=child.get('dtype')
                            )
                        if 'dtype' in child:
                            del child['dtype']
                    if 'maxshape' in child:
                        if 'attributes' not in child:
                            child['attributes'] = {}
                        child['attributes']['maxshape'] = child['maxshape']
                        del child['maxshape']
                    parent.create_array(name, **child)
                else:
                    # It's a group
                    group = parent.create_group(name)
                    create_group_or_dataset(child, group, indent=indent+2)
    results = zarr.create_group(store=MemoryStore({}))
    create_group_or_dataset(tree, results)
    return results
