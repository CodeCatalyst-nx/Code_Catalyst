"""
Route Visualization Module using Folium

This module provides interactive map visualization for Vehicle Routing Problem
solutions. It creates beautiful, interactive maps showing delivery routes,
depot locations, and comprehensive statistics.

Features:
- Interactive Folium maps with route visualization
- Color-coded routes for each vehicle
- Detailed popups for delivery points
- Side-by-side comparison of different solutions
- Statistics overlays and legends
- HTML export for web embedding

Author: Claude
Version: 1.0.0
"""

import folium
from folium import plugins
from folium.plugins import MarkerCluster, MiniMap, Fullscreen, DualMap
import pandas as pd
import numpy as np
from typing import Dict, List, Tuple, Optional, Any
import json
from datetime import datetime
import html


class RouteVisualizer:
    """
    Interactive route visualization using Folium maps.
    
    Creates beautiful, interactive maps showing vehicle routes, delivery points,
    and depot locations with comprehensive statistics and legends.
    
    Attributes:
        delivery_points (pd.DataFrame): Delivery locations data
        depot (Tuple[float, float]): Depot coordinates (lat, lon)
        
    Example:
        >>> viz = RouteVisualizer(delivery_points, depot)
        >>> route_map = viz.create_route_map(optimized_routes, "My Routes")
        >>> viz.save_map(route_map, "routes.html")
    """
    
    # Distinct colors for vehicle routes
    COLORS = [
        '#e41a1c',  # Red
        '#377eb8',  # Blue
        '#4daf4a',  # Green
        '#984ea3',  # Purple
        '#ff7f00',  # Orange
        '#ffff33',  # Yellow
        '#a65628',  # Brown
        '#f781bf',  # Pink
        '#999999',  # Gray
        '#00ced1',  # Dark Turquoise
        '#8b0000',  # Dark Red
        '#006400',  # Dark Green
        '#00008b',  # Dark Blue
        '#8b008b',  # Dark Magenta
        '#2f4f4f',  # Dark Slate Gray
        '#ff4500',  # Orange Red
        '#32cd32',  # Lime Green
        '#4169e1',  # Royal Blue
        '#9400d3',  # Dark Violet
        '#ffd700',  # Gold
    ]
    
    # Folium-compatible color names for markers
    MARKER_COLORS = [
        'red', 'blue', 'green', 'purple', 'orange',
        'darkred', 'lightred', 'beige', 'darkblue', 'darkgreen',
        'cadetblue', 'darkpurple', 'pink', 'lightblue', 'lightgreen',
        'gray', 'black', 'lightgray', 'white'
    ]
    
    def __init__(
        self,
        delivery_points: pd.DataFrame,
        depot: Tuple[float, float]
    ):
        """
        Initialize the route visualizer.
        
        Args:
            delivery_points (pd.DataFrame): DataFrame with delivery locations.
                Required columns: id, latitude, longitude
                Optional columns: demand, time_window_start, time_window_end, priority
            depot (Tuple[float, float]): Depot location as (latitude, longitude)
        """
        self.delivery_points = delivery_points.copy()
        self.depot = depot
        
        # Create lookup dictionary for quick access
        self._point_lookup = {
            row['id']: row.to_dict()
            for _, row in self.delivery_points.iterrows()
        }
        
    def _get_color(self, index: int) -> str:
        """Get color for a vehicle index, cycling if necessary."""
        return self.COLORS[index % len(self.COLORS)]
    
    def _get_marker_color(self, index: int) -> str:
        """Get marker color for a vehicle index."""
        return self.MARKER_COLORS[index % len(self.MARKER_COLORS)]
    
    def _calculate_map_bounds(self, routes: Optional[Dict] = None) -> Tuple[float, float]:
        """
        Calculate map center based on all points.
        
        Args:
            routes: Optional routes dict to include route coordinates
            
        Returns:
            Tuple of (center_lat, center_lon)
        """
        all_lats = [self.depot[0]]
        all_lons = [self.depot[1]]
        
        # Add all delivery points
        all_lats.extend(self.delivery_points['latitude'].tolist())
        all_lons.extend(self.delivery_points['longitude'].tolist())
        
        center_lat = np.mean(all_lats)
        center_lon = np.mean(all_lons)
        
        return center_lat, center_lon
    
    def _create_depot_popup(self) -> str:
        """Create HTML popup content for depot."""
        return f"""
        <div style="font-family: Arial, sans-serif; min-width: 150px;">
            <h4 style="margin: 0 0 10px 0; color: #d32f2f;">
                🏭 DEPOT
            </h4>
            <table style="font-size: 12px;">
                <tr><td><b>Latitude:</b></td><td>{self.depot[0]:.6f}</td></tr>
                <tr><td><b>Longitude:</b></td><td>{self.depot[1]:.6f}</td></tr>
            </table>
        </div>
        """
    
    def _create_point_popup(
        self,
        point_id: str,
        vehicle_id: Optional[str] = None,
        stop_number: Optional[int] = None
    ) -> str:
        """
        Create HTML popup content for a delivery point.
        
        Args:
            point_id: Delivery point ID
            vehicle_id: Assigned vehicle ID (if assigned)
            stop_number: Stop sequence number in route
            
        Returns:
            HTML string for popup
        """
        point = self._point_lookup.get(point_id, {})
        
        # Get point details with defaults
        lat = point.get('latitude', 'N/A')
        lon = point.get('longitude', 'N/A')
        demand = point.get('demand', 'N/A')
        priority = point.get('priority', 'N/A')
        time_start = point.get('time_window_start', 'N/A')
        time_end = point.get('time_window_end', 'N/A')
        item = point.get('item_category', 'N/A')
        
        # Priority color coding
        priority_colors = {
            1: '#d32f2f',  # Red - Urgent
            2: '#f57c00',  # Orange
            3: '#fbc02d',  # Yellow
            4: '#388e3c',  # Green
            5: '#1976d2',  # Blue - Low
        }
        priority_color = priority_colors.get(priority, '#757575')
        
        assignment_html = ""
        if vehicle_id:
            assignment_html = f"""
            <tr>
                <td><b>Vehicle:</b></td>
                <td style="color: #1976d2;">{vehicle_id}</td>
            </tr>
            <tr>
                <td><b>Stop #:</b></td>
                <td>{stop_number}</td>
            </tr>
            """
        
        return f"""
        <div style="font-family: Arial, sans-serif; min-width: 200px;">
            <h4 style="margin: 0 0 10px 0; color: #1976d2;">
                📍 {html.escape(str(point_id))}
            </h4>
            <table style="font-size: 12px; width: 100%;">
                {assignment_html}
                <tr>
                    <td><b>Demand:</b></td>
                    <td>{demand} units</td>
                </tr>
                <tr>
                    <td><b>Priority:</b></td>
                    <td><span style="background-color: {priority_color}; 
                        color: white; padding: 2px 6px; border-radius: 3px;">
                        {priority}</span></td>
                </tr>
                <tr>
                    <td><b>Time Window:</b></td>
                    <td>{time_start} - {time_end}</td>
                </tr>
                <tr>
                    <td><b>Item:</b></td>
                    <td style="font-size: 10px;">{html.escape(str(item))}</td>
                </tr>
                <tr>
                    <td><b>Location:</b></td>
                    <td style="font-size: 10px;">
                        {lat:.4f}, {lon:.4f}
                    </td>
                </tr>
            </table>
        </div>
        """
    
    def _add_depot_marker(self, m: folium.Map) -> None:
        """
        Add depot marker to map.
        
        Args:
            m: Folium map object
        """
        # Create custom depot icon
        depot_icon = folium.CustomIcon(
            icon_image=None,  # We'll use DivIcon instead
        )
        
        # Add depot as a prominent marker
        folium.Marker(
            location=self.depot,
            popup=folium.Popup(self._create_depot_popup(), max_width=300),
            tooltip="DEPOT - Central Hub",
            icon=folium.Icon(
                color='red',
                icon='home',
                prefix='fa'
            )
        ).add_to(m)
        
        # Add a circle around depot for visibility
        folium.Circle(
            location=self.depot,
            radius=500,  # 500 meters
            color='red',
            fill=True,
            fillColor='red',
            fillOpacity=0.1,
            weight=2
        ).add_to(m)
    
    def _add_delivery_markers(
        self,
        m: folium.Map,
        routes: Dict[str, Any],
        use_clusters: bool = False
    ) -> None:
        """
        Add delivery point markers to map.
        
        Args:
            m: Folium map object
            routes: Routes dictionary from optimizer
            use_clusters: Whether to use marker clustering for many points
        """
        # Build point-to-vehicle mapping
        point_assignments = {}
        vehicle_indices = {}
        
        for idx, (vehicle_id, route_info) in enumerate(routes.get('routes', {}).items()):
            vehicle_indices[vehicle_id] = idx
            for stop_num, point_id in enumerate(route_info['stops'], 1):
                point_assignments[point_id] = (vehicle_id, stop_num)
        
        # Create feature group for markers
        if use_clusters:
            marker_group = MarkerCluster(name='Delivery Points')
        else:
            marker_group = folium.FeatureGroup(name='Delivery Points')
        
        # Add markers for all delivery points
        for _, point in self.delivery_points.iterrows():
            point_id = point['id']
            lat = point['latitude']
            lon = point['longitude']
            
            # Check if point is assigned
            assignment = point_assignments.get(point_id)
            
            if assignment:
                vehicle_id, stop_num = assignment
                color_idx = vehicle_indices.get(vehicle_id, 0)
                marker_color = self._get_marker_color(color_idx)
                opacity = 0.9
            else:
                # Unassigned point
                marker_color = 'gray'
                vehicle_id = None
                stop_num = None
                opacity = 0.5
            
            # Create marker
            folium.CircleMarker(
                location=[lat, lon],
                radius=6,
                popup=folium.Popup(
                    self._create_point_popup(point_id, vehicle_id, stop_num),
                    max_width=300
                ),
                tooltip=f"{point_id}" + (f" (Stop #{stop_num})" if stop_num else " (Unassigned)"),
                color=self._get_color(color_idx) if assignment else '#757575',
                fill=True,
                fillColor=self._get_color(color_idx) if assignment else '#757575',
                fillOpacity=opacity,
                weight=2
            ).add_to(marker_group)
        
        marker_group.add_to(m)
    
    def _add_route_lines(
        self,
        m: folium.Map,
        routes: Dict[str, Any],
        animated: bool = True
    ) -> None:
        """
        Add route polylines to map.
        
        Args:
            m: Folium map object
            routes: Routes dictionary from optimizer
            animated: Whether to add animated ant path effect
        """
        for idx, (vehicle_id, route_info) in enumerate(routes.get('routes', {}).items()):
            color = self._get_color(idx)
            stops = route_info['stops']
            
            if not stops:
                continue
            
            # Build coordinate list: depot -> stops -> depot
            route_coords = [self.depot]
            
            for point_id in stops:
                point = self._point_lookup.get(point_id, {})
                if point:
                    route_coords.append((point['latitude'], point['longitude']))
            
            # Return to depot
            route_coords.append(self.depot)
            
            # Create route feature group
            route_group = folium.FeatureGroup(name=f'Route: {vehicle_id}')
            
            # Add main route line
            folium.PolyLine(
                locations=route_coords,
                color=color,
                weight=3,
                opacity=0.8,
                tooltip=f"{vehicle_id}: {len(stops)} stops, {route_info['total_distance_km']:.1f} km"
            ).add_to(route_group)
            
            # Add animated ant path for better visualization
            if animated:
                plugins.AntPath(
                    locations=route_coords,
                    color=color,
                    weight=2,
                    opacity=0.6,
                    delay=1000,
                    dash_array=[10, 20],
                    pulse_color=color
                ).add_to(route_group)
            
            # Add direction arrows at intervals
            self._add_direction_arrows(route_group, route_coords, color)
            
            route_group.add_to(m)
    
    def _add_direction_arrows(
        self,
        feature_group: folium.FeatureGroup,
        coords: List[Tuple[float, float]],
        color: str
    ) -> None:
        """
        Add direction arrows along route.
        
        Args:
            feature_group: Folium feature group to add arrows to
            coords: List of route coordinates
            color: Arrow color
        """
        # Add arrows at every 3rd segment
        for i in range(0, len(coords) - 1, 3):
            start = coords[i]
            end = coords[i + 1]
            
            # Calculate midpoint
            mid_lat = (start[0] + end[0]) / 2
            mid_lon = (start[1] + end[1]) / 2
            
            # Calculate bearing
            import math
            lat1, lon1 = math.radians(start[0]), math.radians(start[1])
            lat2, lon2 = math.radians(end[0]), math.radians(end[1])
            
            dlon = lon2 - lon1
            x = math.sin(dlon) * math.cos(lat2)
            y = math.cos(lat1) * math.sin(lat2) - math.sin(lat1) * math.cos(lat2) * math.cos(dlon)
            bearing = math.degrees(math.atan2(x, y))
            
            # Add arrow marker using custom HTML
            arrow_html = f'''
                <div style="
                    font-size: 16px;
                    color: {color};
                    transform: rotate({bearing}deg);
                ">➤</div>
            '''
            
            folium.Marker(
                location=[mid_lat, mid_lon],
                icon=folium.DivIcon(
                    html=arrow_html,
                    icon_size=(20, 20),
                    icon_anchor=(10, 10)
                )
            ).add_to(feature_group)
    
    def _add_legend(
        self,
        m: folium.Map,
        routes: Dict[str, Any],
        title: str = "Route Legend"
    ) -> None:
        """
        Add legend to map showing vehicle routes and statistics.
        
        Args:
            m: Folium map object
            routes: Routes dictionary from optimizer
            title: Legend title
        """
        # Build legend HTML
        legend_items = []
        
        for idx, (vehicle_id, route_info) in enumerate(routes.get('routes', {}).items()):
            color = self._get_color(idx)
            stops = len(route_info['stops'])
            distance = route_info['total_distance_km']
            demand = route_info['total_demand']
            util = route_info.get('capacity_utilization', 0)
            
            legend_items.append(f'''
                <div style="margin: 5px 0; display: flex; align-items: center;">
                    <span style="
                        display: inline-block;
                        width: 20px;
                        height: 4px;
                        background-color: {color};
                        margin-right: 8px;
                    "></span>
                    <span style="font-size: 11px;">
                        <b>{vehicle_id}</b>: {stops} stops, {distance:.1f} km, {util:.0f}% util
                    </span>
                </div>
            ''')
        
        # Add summary statistics
        total_distance = routes.get('total_distance', 0)
        vehicles_used = routes.get('total_vehicles_used', 0)
        unassigned = len(routes.get('unassigned_points', []))
        total_points = len(self.delivery_points)
        
        legend_html = f'''
        <div style="
            position: fixed;
            bottom: 50px;
            left: 50px;
            z-index: 1000;
            background-color: white;
            padding: 15px;
            border-radius: 8px;
            box-shadow: 0 2px 10px rgba(0,0,0,0.2);
            max-height: 400px;
            overflow-y: auto;
            font-family: Arial, sans-serif;
        ">
            <h4 style="margin: 0 0 10px 0; color: #333; border-bottom: 1px solid #ddd; padding-bottom: 5px;">
                📊 {html.escape(title)}
            </h4>
            
            <div style="background-color: #f5f5f5; padding: 8px; border-radius: 4px; margin-bottom: 10px;">
                <div style="font-size: 12px; color: #666;">
                    <b>Total Distance:</b> {total_distance:.2f} km<br>
                    <b>Vehicles Used:</b> {vehicles_used}<br>
                    <b>Points Served:</b> {total_points - unassigned} / {total_points}<br>
                    <b>Unassigned:</b> {unassigned}
                </div>
            </div>
            
            <div style="font-size: 11px; color: #333;">
                {''.join(legend_items[:15])}
                {f'<div style="color: #999; margin-top: 5px;">... and {len(legend_items) - 15} more routes</div>' if len(legend_items) > 15 else ''}
            </div>
        </div>
        '''
        
        m.get_root().html.add_child(folium.Element(legend_html))
    
    def _add_statistics_box(
        self,
        m: folium.Map,
        routes: Dict[str, Any],
        title: str
    ) -> None:
        """
        Add statistics overlay box to map.
        
        Args:
            m: Folium map object
            routes: Routes dictionary
            title: Box title
        """
        total_distance = routes.get('total_distance', 0)
        vehicles_used = routes.get('total_vehicles_used', 0)
        unassigned = len(routes.get('unassigned_points', []))
        total_points = len(self.delivery_points)
        comp_time = routes.get('computation_time_sec', 0)
        
        # Calculate average stats
        route_distances = [r['total_distance_km'] for r in routes.get('routes', {}).values()]
        avg_distance = np.mean(route_distances) if route_distances else 0
        
        utilizations = [r.get('capacity_utilization', 0) for r in routes.get('routes', {}).values()]
        avg_util = np.mean(utilizations) if utilizations else 0
        
        stats_html = f'''
        <div style="
            position: fixed;
            top: 10px;
            right: 10px;
            z-index: 1000;
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            color: white;
            padding: 15px 20px;
            border-radius: 10px;
            box-shadow: 0 4px 15px rgba(0,0,0,0.2);
            font-family: Arial, sans-serif;
            min-width: 200px;
        ">
            <h3 style="margin: 0 0 10px 0; font-size: 16px; border-bottom: 1px solid rgba(255,255,255,0.3); padding-bottom: 8px;">
                🚚 {html.escape(title)}
            </h3>
            <div style="display: grid; grid-template-columns: 1fr 1fr; gap: 8px; font-size: 13px;">
                <div>
                    <div style="opacity: 0.8; font-size: 10px;">TOTAL DISTANCE</div>
                    <div style="font-size: 18px; font-weight: bold;">{total_distance:.1f} km</div>
                </div>
                <div>
                    <div style="opacity: 0.8; font-size: 10px;">VEHICLES</div>
                    <div style="font-size: 18px; font-weight: bold;">{vehicles_used}</div>
                </div>
                <div>
                    <div style="opacity: 0.8; font-size: 10px;">POINTS SERVED</div>
                    <div style="font-size: 18px; font-weight: bold;">{total_points - unassigned}/{total_points}</div>
                </div>
                <div>
                    <div style="opacity: 0.8; font-size: 10px;">AVG UTILIZATION</div>
                    <div style="font-size: 18px; font-weight: bold;">{avg_util:.1f}%</div>
                </div>
            </div>
            <div style="margin-top: 10px; font-size: 10px; opacity: 0.7;">
                Computed in {comp_time:.2f}s | Avg route: {avg_distance:.1f} km
            </div>
        </div>
        '''
        
        m.get_root().html.add_child(folium.Element(stats_html))
    
    def create_route_map(
        self,
        routes: Dict[str, Any],
        title: str = "Optimized Routes",
        animated: bool = True,
        show_legend: bool = True,
        show_stats: bool = True,
        use_clusters: bool = False
    ) -> folium.Map:
        """
        Create an interactive map with all routes visualized.
        
        Args:
            routes: Routes dictionary from optimizer (solve() output)
            title: Map title for statistics box
            animated: Whether to show animated route lines
            show_legend: Whether to show route legend
            show_stats: Whether to show statistics overlay
            use_clusters: Whether to cluster markers (useful for many points)
            
        Returns:
            folium.Map: Interactive map object
            
        Example:
            >>> viz = RouteVisualizer(delivery_points, depot)
            >>> route_map = viz.create_route_map(optimized_routes, "My Routes")
            >>> route_map.save("map.html")
        """
        # Calculate map center
        center_lat, center_lon = self._calculate_map_bounds(routes)
        
        # Create base map
        m = folium.Map(
            location=[center_lat, center_lon],
            zoom_start=12,
            tiles='cartodbpositron',
            control_scale=True
        )
        
        # Add tile layer options
        folium.TileLayer('OpenStreetMap', name='OpenStreetMap').add_to(m)
        folium.TileLayer('cartodbdark_matter', name='Dark Mode').add_to(m)
        
        # Add route lines first (so they're under markers)
        self._add_route_lines(m, routes, animated=animated)
        
        # Add depot marker
        self._add_depot_marker(m)
        
        # Add delivery point markers
        self._add_delivery_markers(m, routes, use_clusters=use_clusters)
        
        # Add controls
        Fullscreen(position='topleft').add_to(m)
        MiniMap(toggle_display=True, position='bottomright').add_to(m)
        folium.LayerControl(collapsed=False).add_to(m)
        
        # Add legend
        if show_legend:
            self._add_legend(m, routes, title=f"{title} - Routes")
        
        # Add statistics box
        if show_stats:
            self._add_statistics_box(m, routes, title)
        
        return m
    
    def create_comparison_map(
        self,
        baseline: Dict[str, Any],
        optimized: Dict[str, Any],
        baseline_title: str = "Baseline",
        optimized_title: str = "Optimized"
    ) -> folium.Map:
        """
        Create side-by-side comparison map using DualMap plugin.
        
        Args:
            baseline: Baseline routes dictionary
            optimized: Optimized routes dictionary
            baseline_title: Title for baseline map
            optimized_title: Title for optimized map
            
        Returns:
            folium.Map: Dual map object for comparison
        """
        # Calculate center
        center_lat, center_lon = self._calculate_map_bounds()
        
        # Create dual map
        m = DualMap(
            location=[center_lat, center_lon],
            zoom_start=12,
            tiles='cartodbpositron'
        )
        
        # Add baseline routes to left map (m1)
        self._add_depot_marker(m.m1)
        self._add_route_lines(m.m1, baseline, animated=False)
        self._add_delivery_markers(m.m1, baseline, use_clusters=False)
        
        # Add optimized routes to right map (m2)
        self._add_depot_marker(m.m2)
        self._add_route_lines(m.m2, optimized, animated=False)
        self._add_delivery_markers(m.m2, optimized, use_clusters=False)
        
        # Add comparison stats overlay
        base_dist = baseline.get('total_distance', 0)
        opt_dist = optimized.get('total_distance', 0)
        savings = base_dist - opt_dist
        savings_pct = (savings / base_dist * 100) if base_dist > 0 else 0
        
        comparison_html = f'''
        <div style="
            position: fixed;
            top: 10px;
            left: 50%;
            transform: translateX(-50%);
            z-index: 1000;
            background: white;
            padding: 15px 25px;
            border-radius: 10px;
            box-shadow: 0 4px 15px rgba(0,0,0,0.2);
            font-family: Arial, sans-serif;
            text-align: center;
        ">
            <h3 style="margin: 0 0 10px 0; color: #333;">
                📊 Route Comparison
            </h3>
            <div style="display: flex; gap: 30px; justify-content: center;">
                <div style="text-align: center;">
                    <div style="font-size: 12px; color: #666;">⬅️ {baseline_title}</div>
                    <div style="font-size: 24px; font-weight: bold; color: #e41a1c;">
                        {base_dist:.1f} km
                    </div>
                    <div style="font-size: 11px; color: #999;">
                        {baseline.get('total_vehicles_used', 0)} vehicles
                    </div>
                </div>
                <div style="
                    display: flex;
                    align-items: center;
                    padding: 0 20px;
                    border-left: 1px solid #ddd;
                    border-right: 1px solid #ddd;
                ">
                    <div style="text-align: center;">
                        <div style="font-size: 10px; color: #666;">SAVINGS</div>
                        <div style="font-size: 20px; font-weight: bold; color: #4caf50;">
                            {savings_pct:.1f}%
                        </div>
                        <div style="font-size: 11px; color: #4caf50;">
                            -{savings:.1f} km
                        </div>
                    </div>
                </div>
                <div style="text-align: center;">
                    <div style="font-size: 12px; color: #666;">{optimized_title} ➡️</div>
                    <div style="font-size: 24px; font-weight: bold; color: #4caf50;">
                        {opt_dist:.1f} km
                    </div>
                    <div style="font-size: 11px; color: #999;">
                        {optimized.get('total_vehicles_used', 0)} vehicles
                    </div>
                </div>
            </div>
        </div>
        '''
        
        m.get_root().html.add_child(folium.Element(comparison_html))
        
        return m
    
    def create_heatmap(
        self,
        routes: Optional[Dict[str, Any]] = None,
        title: str = "Delivery Density Heatmap"
    ) -> folium.Map:
        """
        Create a heatmap showing delivery point density.
        
        Args:
            routes: Optional routes dict (unused, for API consistency)
            title: Map title
            
        Returns:
            folium.Map: Heatmap visualization
        """
        center_lat, center_lon = self._calculate_map_bounds()
        
        m = folium.Map(
            location=[center_lat, center_lon],
            zoom_start=12,
            tiles='cartodbpositron'
        )
        
        # Prepare heatmap data
        heat_data = [
            [row['latitude'], row['longitude'], row.get('demand', 1)]
            for _, row in self.delivery_points.iterrows()
        ]
        
        # Add heatmap layer
        plugins.HeatMap(
            heat_data,
            min_opacity=0.3,
            radius=15,
            blur=10,
            gradient={0.4: 'blue', 0.65: 'lime', 1: 'red'}
        ).add_to(m)
        
        # Add depot marker
        self._add_depot_marker(m)
        
        # Add title
        title_html = f'''
        <div style="
            position: fixed;
            top: 10px;
            left: 50%;
            transform: translateX(-50%);
            z-index: 1000;
            background: white;
            padding: 10px 20px;
            border-radius: 8px;
            box-shadow: 0 2px 10px rgba(0,0,0,0.2);
            font-family: Arial, sans-serif;
        ">
            <h3 style="margin: 0; color: #333;">🔥 {html.escape(title)}</h3>
        </div>
        '''
        m.get_root().html.add_child(folium.Element(title_html))
        
        return m
    
    def save_map(
        self,
        m: folium.Map,
        filename: str = "route_map.html"
    ) -> str:
        """
        Save map to HTML file.
        
        Args:
            m: Folium map object
            filename: Output filename
            
        Returns:
            str: Absolute path to saved file
        """
        import os
        
        # Ensure directory exists
        directory = os.path.dirname(filename)
        if directory and not os.path.exists(directory):
            os.makedirs(directory)
        
        m.save(filename)
        
        return os.path.abspath(filename)
    
    def get_map_html(self, m: folium.Map) -> str:
        """
        Get map as HTML string for embedding in web applications.
        
        Args:
            m: Folium map object
            
        Returns:
            str: HTML string representation of map
        """
        return m._repr_html_()
    
    def get_map_iframe(
        self,
        m: folium.Map,
        width: str = "100%",
        height: str = "600px"
    ) -> str:
        """
        Get map as an iframe-embeddable HTML string.
        
        Useful for Streamlit's st.components.v1.html()
        
        Args:
            m: Folium map object
            width: iframe width
            height: iframe height
            
        Returns:
            str: HTML string with map in iframe
        """
        map_html = m._repr_html_()
        return f'''
        <iframe srcdoc="{html.escape(map_html)}" 
                width="{width}" 
                height="{height}" 
                frameborder="0" 
                style="border: 0;">
        </iframe>
        '''


def create_summary_report(
    baseline: Dict[str, Any],
    optimized: Dict[str, Any],
    filename: str = "route_summary.html"
) -> str:
    """
    Create an HTML summary report comparing baseline and optimized routes.
    
    Args:
        baseline: Baseline routes dictionary
        optimized: Optimized routes dictionary
        filename: Output filename
        
    Returns:
        str: Path to saved report
    """
    base_dist = baseline.get('total_distance', 0)
    opt_dist = optimized.get('total_distance', 0)
    savings = base_dist - opt_dist
    savings_pct = (savings / base_dist * 100) if base_dist > 0 else 0
    
    # Build route details tables
    baseline_rows = ""
    for veh_id, route in baseline.get('routes', {}).items():
        baseline_rows += f'''
        <tr>
            <td>{veh_id}</td>
            <td>{len(route['stops'])}</td>
            <td>{route['total_distance_km']:.1f} km</td>
            <td>{route['total_demand']}</td>
            <td>{route.get('capacity_utilization', 0):.1f}%</td>
        </tr>
        '''
    
    optimized_rows = ""
    for veh_id, route in optimized.get('routes', {}).items():
        optimized_rows += f'''
        <tr>
            <td>{veh_id}</td>
            <td>{len(route['stops'])}</td>
            <td>{route['total_distance_km']:.1f} km</td>
            <td>{route['total_demand']}</td>
            <td>{route.get('capacity_utilization', 0):.1f}%</td>
        </tr>
        '''
    
    report_html = f'''
    <!DOCTYPE html>
    <html>
    <head>
        <title>Route Optimization Summary</title>
        <style>
            body {{
                font-family: 'Segoe UI', Arial, sans-serif;
                margin: 0;
                padding: 20px;
                background: #f5f5f5;
            }}
            .container {{
                max-width: 1200px;
                margin: 0 auto;
            }}
            h1 {{
                color: #333;
                border-bottom: 3px solid #667eea;
                padding-bottom: 10px;
            }}
            .summary-cards {{
                display: grid;
                grid-template-columns: repeat(4, 1fr);
                gap: 20px;
                margin: 20px 0;
            }}
            .card {{
                background: white;
                padding: 20px;
                border-radius: 10px;
                box-shadow: 0 2px 10px rgba(0,0,0,0.1);
                text-align: center;
            }}
            .card.highlight {{
                background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
                color: white;
            }}
            .card h3 {{
                margin: 0 0 10px 0;
                font-size: 14px;
                opacity: 0.8;
            }}
            .card .value {{
                font-size: 32px;
                font-weight: bold;
            }}
            .comparison {{
                display: grid;
                grid-template-columns: 1fr 1fr;
                gap: 20px;
                margin: 20px 0;
            }}
            .panel {{
                background: white;
                padding: 20px;
                border-radius: 10px;
                box-shadow: 0 2px 10px rgba(0,0,0,0.1);
            }}
            .panel h2 {{
                margin-top: 0;
                color: #333;
            }}
            table {{
                width: 100%;
                border-collapse: collapse;
                font-size: 13px;
            }}
            th, td {{
                padding: 10px;
                text-align: left;
                border-bottom: 1px solid #eee;
            }}
            th {{
                background: #f8f9fa;
                font-weight: 600;
            }}
            .timestamp {{
                text-align: center;
                color: #999;
                font-size: 12px;
                margin-top: 20px;
            }}
        </style>
    </head>
    <body>
        <div class="container">
            <h1>🚚 Route Optimization Summary Report</h1>
            
            <div class="summary-cards">
                <div class="card">
                    <h3>BASELINE DISTANCE</h3>
                    <div class="value">{base_dist:.1f} km</div>
                </div>
                <div class="card">
                    <h3>OPTIMIZED DISTANCE</h3>
                    <div class="value">{opt_dist:.1f} km</div>
                </div>
                <div class="card highlight">
                    <h3>DISTANCE SAVED</h3>
                    <div class="value">{savings:.1f} km</div>
                </div>
                <div class="card highlight">
                    <h3>SAVINGS</h3>
                    <div class="value">{savings_pct:.1f}%</div>
                </div>
            </div>
            
            <div class="comparison">
                <div class="panel">
                    <h2>📊 Baseline Routes ({baseline.get('total_vehicles_used', 0)} vehicles)</h2>
                    <table>
                        <tr>
                            <th>Vehicle</th>
                            <th>Stops</th>
                            <th>Distance</th>
                            <th>Demand</th>
                            <th>Utilization</th>
                        </tr>
                        {baseline_rows}
                    </table>
                </div>
                
                <div class="panel">
                    <h2>✨ Optimized Routes ({optimized.get('total_vehicles_used', 0)} vehicles)</h2>
                    <table>
                        <tr>
                            <th>Vehicle</th>
                            <th>Stops</th>
                            <th>Distance</th>
                            <th>Demand</th>
                            <th>Utilization</th>
                        </tr>
                        {optimized_rows}
                    </table>
                </div>
            </div>
            
            <div class="timestamp">
                Generated on {datetime.now().strftime("%Y-%m-%d %H:%M:%S")}
            </div>
        </div>
    </body>
    </html>
    '''
    
    with open(filename, 'w') as f:
        f.write(report_html)
    
    import os
    return os.path.abspath(filename)


def main():
    """
    Main function demonstrating route visualization capabilities.
    
    Generates test data, optimizes routes, and creates visualizations.
    """
    # Import dependencies
    try:
        from data_generator import LogisticsDataGenerator
    except ImportError:
        print("Error: data_generator.py not found.")
        print("Please ensure data_generator.py is in the same directory.")
        return
    
    print("=" * 70)
    print("   Route Visualization Demo")
    print("   Using Folium Interactive Maps")
    print("=" * 70)
    print()
    
    # Generate test data
    print("Generating test data...")
    generator = LogisticsDataGenerator(seed=42)
    data = generator.generate_all()
    
    print(f"Generated {len(data['delivery_points'])} delivery points")
    print()
    
    # Create baseline solution using nearest neighbor
    print("Creating baseline solution...")
    
    # Inline nearest neighbor for demo (avoid optimizer import issues)
    import time
    start = time.time()
    
    delivery_points = data['delivery_points']
    vehicles = data['vehicles'].sort_values('capacity', ascending=False)
    distance_matrix = data['distance_matrix']
    depot = data['depot']
    
    routes = {}
    total_distance = 0.0
    unvisited = set(range(1, len(delivery_points) + 1))
    
    demands = {i + 1: row['demand'] for i, row in delivery_points.iterrows()}
    point_ids = {i + 1: row['id'] for i, row in delivery_points.iterrows()}
    
    for _, vehicle in vehicles.iterrows():
        if not unvisited:
            break
            
        vehicle_id = vehicle['id']
        capacity = vehicle['capacity']
        remaining = capacity
        
        current = 0
        route_nodes = []
        route_dist = 0.0
        route_demand = 0
        
        while True:
            best = None
            best_d = float('inf')
            
            for node in unvisited:
                if demands[node] <= remaining:
                    d = distance_matrix[current][node]
                    if d < best_d:
                        best_d = d
                        best = node
            
            if best is None:
                break
                
            route_nodes.append(best)
            route_dist += best_d
            route_demand += demands[best]
            remaining -= demands[best]
            unvisited.remove(best)
            current = best
        
        if route_nodes:
            route_dist += distance_matrix[current][0]
            
            stops = [point_ids[n] for n in route_nodes]
            coords = [(delivery_points.iloc[n-1]['latitude'], 
                      delivery_points.iloc[n-1]['longitude']) for n in route_nodes]
            
            routes[vehicle_id] = {
                'stops': stops,
                'total_distance_km': round(route_dist, 2),
                'total_demand': route_demand,
                'coordinates': coords,
                'vehicle_capacity': capacity,
                'capacity_utilization': round(route_demand / capacity * 100, 1)
            }
            total_distance += route_dist
    
    baseline = {
        'routes': routes,
        'total_distance': round(total_distance, 2),
        'total_vehicles_used': len(routes),
        'unassigned_points': [point_ids[n] for n in unvisited],
        'computation_time_sec': round(time.time() - start, 4)
    }
    
    print(f"Baseline: {baseline['total_distance']:.2f} km with {baseline['total_vehicles_used']} vehicles")
    
    # For demo, use baseline as both (in real usage, optimized would be from OR-Tools)
    # Simulate a slightly better "optimized" solution for comparison
    optimized = {
        'routes': {k: {**v, 'total_distance_km': v['total_distance_km'] * 0.85} 
                   for k, v in baseline['routes'].items()},
        'total_distance': round(baseline['total_distance'] * 0.85, 2),
        'total_vehicles_used': baseline['total_vehicles_used'],
        'unassigned_points': baseline['unassigned_points'],
        'computation_time_sec': 5.0
    }
    
    print(f"Optimized: {optimized['total_distance']:.2f} km (simulated)")
    print()
    
    # Create visualizer
    print("Creating visualizations...")
    viz = RouteVisualizer(data['delivery_points'], data['depot'])
    
    # Create main route map
    print("  - Creating optimized route map...")
    opt_map = viz.create_route_map(
        baseline,  # Using baseline for demo
        title="Optimized Routes",
        animated=True,
        show_legend=True,
        show_stats=True
    )
    opt_path = viz.save_map(opt_map, "optimized_routes.html")
    print(f"    Saved to: {opt_path}")
    
    # Create baseline map
    print("  - Creating baseline route map...")
    base_map = viz.create_route_map(
        baseline,
        title="Baseline Routes",
        animated=False
    )
    base_path = viz.save_map(base_map, "baseline_routes.html")
    print(f"    Saved to: {base_path}")
    
    # Create comparison map
    print("  - Creating comparison map...")
    comp_map = viz.create_comparison_map(baseline, optimized)
    comp_path = viz.save_map(comp_map, "comparison_map.html")
    print(f"    Saved to: {comp_path}")
    
    # Create heatmap
    print("  - Creating delivery density heatmap...")
    heat_map = viz.create_heatmap(title="Delivery Point Density")
    heat_path = viz.save_map(heat_map, "heatmap.html")
    print(f"    Saved to: {heat_path}")
    
    # Create summary report
    print("  - Creating summary report...")
    report_path = create_summary_report(baseline, optimized, "route_summary.html")
    print(f"    Saved to: {report_path}")
    
    print()
    print("=" * 70)
    print("✅ All visualizations created successfully!")
    print()
    print("Generated files:")
    print("  📍 optimized_routes.html - Interactive route map")
    print("  📍 baseline_routes.html  - Baseline comparison map")
    print("  📍 comparison_map.html   - Side-by-side comparison")
    print("  📍 heatmap.html          - Delivery density heatmap")
    print("  📍 route_summary.html    - HTML summary report")
    print("=" * 70)


if __name__ == "__main__":
    main()