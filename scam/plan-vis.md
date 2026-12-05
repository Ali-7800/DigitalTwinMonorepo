# Development Plan - Visualization Geometry Factory API

This plan follows TDD principles: each item represents a test to write first, then implement the minimum code to make it pass.

## General Guidelines

- Each test should be written first (Red), then implement minimum code to pass (Green), then refactor if needed
- Separate structural changes (renaming, extracting methods) from behavioral changes (adding functionality)
- Commit frequently: structural changes separately from behavioral changes
- Run all tests (except long-running ones) after each change
- Focus on one test at a time
- Tests should be independent and runnable in isolation
- Skip tests that require Open3D if the package is not available (use pytest.skip or similar)

## Setup & Infrastructure

- Open3D and imageio are optional dependencies (handled via support_import)
- Tests should work with actual Open3D geometries (not mocks) when Open3D is available
- Use numpy arrays with known test data for deterministic results
- Create test fixtures for SimulationData-like structures when needed

## Feature: Visualization Geometry Factory

The visualization module provides geometry factory functions that convert rodscam data structures into Open3D geometries, allowing users to create visualizations while maintaining full control over the Open3D visualizer.

**API Design**: Provide helper functions that create/update Open3D geometries from rodscam data, without wrapping the Open3D visualizer itself. This allows advanced users to customize the visualization while simple users get convenient helpers.

### File Structure

```
src/rodscam/visualization/
├── __init__.py              # Export main functions
├── geometry.py              # Geometry creation/update functions
├── coloring.py              # Color generation utilities
└── animation.py             # Optional animation helpers
```

### TDD Instructions

**Phase 1: Basic Geometry Creation (Foundation) - COMPLETED**

- [x] Test: `create_lineset.from_simulation_data()` exists and can be imported from `rodscam.visualization.open3d`
- [x] Test: `create_lineset.from_simulation_data()` returns tuple of (rod_linesets, update_fn)
- [x] Test: `update_fn` updates LineSets in-place with correct positions and colors
- [x] Test: Low-level `create_rod_lineset()` function works correctly (used internally)

**Phase 1b: SimulationData Integration (Lineset API)**

- [x] Test: `create_lineset()` returns list of LineSets. For single rod data, should return list with one LineSet. Verify each is an instance of `o3d.geometry.LineSet`.
- [x] Test: `create_lineset()` handles different time frames. When called with `time_frame=1`, should extract positions from the second time frame.
- [x] Test: `create_lineset()` validates time_frame. Should raise `IndexError` if `time_frame` is out of bounds (negative or >= T).
- [x] Test: `create_lineset()` accepts optional `colors` parameter as string "index". When colors="index", should generate gradient colors based on element index.
- [x] Test: `update_fn` updates all LineSets in-place. After calling `update_fn(frame_idx)`, all LineSet points should match positions from `data.position_collection[frame_idx]`.
- [x] Test: `update_fn` updates colors when colors parameter was provided. If colors were set during creation, update_fn should update colors for the new frame.
- [x] Test: `update_fn` validates frame_idx. Should raise `IndexError` if `frame_idx` is out of bounds (negative or >= T).
- [x] Test: Verify `examples/load_data.py` runs without errors after updates.

**Phase 2: Contact PointCloud API (Mirrors Lineset API)**

- [x] Test: `create_contact_pointcloud.from_simulation_data()` exists and can be imported from `rodscam.visualization.open3d`: `import rodscam.visualization.open3d as rodvis; rodvis.create_contact_pointcloud.from_simulation_data(...)`. The function should accept `SimulationData` object, optional `time_frame` parameter (default 0), and optional `colors` parameter. `colors` can be string "labels" to color by contact labels.
- [x] Test: `create_contact_pointcloud.from_simulation_data()` returns a tuple of (contact_pointclouds, update_fn). contact_pointclouds should be a list of Open3D PointCloud objects, update_fn should be a callable function. update_fn should accept a single `frame_idx` parameter.
- [x] Test: `create_contact_pointcloud.from_simulation_data()` creates PointCloud with correct positions. Positions should be element positions (midpoints between nodes) from `data.element_positions_at(time_frame)` or equivalent.
- [x] Test: `create_contact_pointcloud.from_simulation_data()` with `colors="labels"` only shows contact points where `data.contact_labels[time_frame]` is True. Non-contact elements should be filtered out.
- [x] Test: `update_fn` validates frame_idx. Should raise `IndexError` if `frame_idx` is out of bounds (negative or >= T).
- [x] Test: `create_contact_pointcloud.from_simulation_data()` handles empty contacts gracefully. When no contacts exist at a frame, should return PointCloud with zero points (not raise error).

**Phase 2b: Contact PointCloud Caching Feature**

- [x] Test: `create_contact_pointcloud.from_simulation_data()` accepts optional `cache_frames` parameter (int). When `cache_frames` is not provided (None), PointCloud shows only current frame's contact points (no caching).
- [x] Test: `create_contact_pointcloud.from_simulation_data()` with `cache_frames=1` shows only the current frame's contact points. After calling `update_fn(frame_idx)`, PointCloud should contain only contact points from `frame_idx`, not previous frames.
- [x] Test: `create_contact_pointcloud.from_simulation_data()` with `cache_frames=3` accumulates contact points over frames. After calling `update_fn(0)`, `update_fn(1)`, `update_fn(2)`, PointCloud should contain contact points from frames 0, 1, and 2.
- [x] Test: `create_contact_pointcloud.from_simulation_data()` with `cache_frames=3` maintains only last N frames. After calling `update_fn(0)`, `update_fn(1)`, `update_fn(2)`, `update_fn(3)`, PointCloud should contain contact points from frames 1, 2, and 3 (frame 0 should be removed).
- [x] Test: `create_contact_pointcloud.from_simulation_data()` with `cache_frames=3` handles frame wraparound correctly. When `update_fn` is called with frame indices that wrap around (e.g., T-1, 0, 1), cache should maintain correct order and limit.
- [x] Test: `create_contact_pointcloud.from_simulation_data()` with `cache_frames=0` behaves same as `cache_frames=None`. Should show only current frame's contact points.
- [x] Test: `create_contact_pointcloud.from_simulation_data()` with `cache_frames` handles varying number of contacts per frame. If frame 0 has 2 contacts, frame 1 has 0 contacts, frame 2 has 3 contacts, and `cache_frames=2`, after updating through all frames, PointCloud should contain contacts from the last 2 frames with contacts.
- [x] Test: `create_contact_pointcloud.from_simulation_data()` with `cache_frames` validates parameter. Should raise `ValueError` if `cache_frames` is negative.
- [x] Test: `create_contact_pointcloud.from_simulation_data()` with `cache_frames` works correctly with `colors="labels"` parameter. Cached points should maintain their colors from the frame they were added.


## Implementation Notes

### API Design: Consistent Pattern for All Geometries

Both `create_lineset` and `create_contact_pointcloud` follow the same API pattern:

### Key Design Principles

1. **Consistent API**: Both functions use `.from_simulation_data()` method-style API
2. **Closure-based updates**: `update_fn` is a closure that captures `data` and geometries
3. **In-place updates**: All geometries are updated in-place (no new objects created)
4. **User control**: User maintains full control over Open3D Visualizer
5. **Simple color schemes**: String-based color options (`"index"`, `"labels"`) for common cases
