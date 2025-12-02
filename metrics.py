"""
Delivery Route Metrics and KPI Visualization Module

This module provides comprehensive metrics calculation and visualization
for Vehicle Routing Problem solutions using Plotly for interactive charts.

Features:
- Route metrics calculation (distance, time, fuel, emissions)
- Savings and comparison analysis
- Professional Plotly visualizations
- Streamlit-compatible dashboard components

"""

import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from typing import Dict, List, Tuple, Optional, Any
from dataclasses import dataclass
from enum import Enum


class MetricType(Enum):
    """Enumeration of metric types for categorization."""
    DISTANCE = "distance"
    TIME = "time"
    COST = "cost"
    ENVIRONMENTAL = "environmental"
    EFFICIENCY = "efficiency"


@dataclass
class RouteMetrics:
    """Data class for storing comprehensive route metrics."""
    total_distance_km: float
    total_time_hours: float
    fuel_consumption_liters: float
    fuel_cost_inr: float
    co2_emissions_kg: float
    vehicles_used: int
    points_served: int
    points_unserved: int
    avg_utilization_percent: float
    cost_per_point: float
    avg_route_distance: float
    avg_stops_per_vehicle: float


class MetricsCalculator:
    """
    Calculator for delivery route metrics and KPIs.
    
    Computes comprehensive metrics including distance, time, fuel consumption,
    costs, and environmental impact for vehicle routing solutions.
    
    Attributes:
        delivery_points (pd.DataFrame): Delivery location data
        vehicles (pd.DataFrame): Vehicle fleet data
        
    Constants:
        FUEL_EFFICIENCY_KM_PER_LITER: Average fuel efficiency (default: 8)
        FUEL_COST_PER_LITER: Fuel cost in INR (default: 100)
        CO2_KG_PER_LITER: CO2 emissions per liter fuel (default: 2.3)
        TIME_PER_STOP_MINUTES: Service time per delivery (default: 5)
        
    Example:
        >>> calc = MetricsCalculator(delivery_points, vehicles)
        >>> metrics = calc.calculate_route_metrics(optimized_routes)
        >>> print(f"Total cost: ₹{metrics['total_cost_inr']:.0f}")
    """
    
    # Default constants
    FUEL_EFFICIENCY_KM_PER_LITER = 8.0
    FUEL_COST_PER_LITER = 100.0  # INR
    CO2_KG_PER_LITER = 2.3
    TIME_PER_STOP_MINUTES = 5.0
    
    # Vehicle type specific fuel efficiency
    VEHICLE_FUEL_EFFICIENCY = {
        'bike': 40.0,    # km per liter
        'van': 10.0,     # km per liter
        'truck': 5.0     # km per liter
    }
    
    def __init__(
        self,
        delivery_points: pd.DataFrame,
        vehicles: pd.DataFrame,
        fuel_cost_per_liter: float = 100.0,
        time_per_stop_minutes: float = 5.0
    ):
        """
        Initialize the metrics calculator.
        
        Args:
            delivery_points: DataFrame with delivery point data
            vehicles: DataFrame with vehicle fleet data
            fuel_cost_per_liter: Fuel cost in INR (default: 100)
            time_per_stop_minutes: Service time per stop (default: 5)
        """
        self.delivery_points = delivery_points.copy()
        self.vehicles = vehicles.copy()
        self.fuel_cost_per_liter = fuel_cost_per_liter
        self.time_per_stop_minutes = time_per_stop_minutes
        
        # Create vehicle lookup
        self._vehicle_lookup = {
            row['id']: row.to_dict()
            for _, row in self.vehicles.iterrows()
        }
        
    def _get_vehicle_fuel_efficiency(self, vehicle_id: str) -> float:
        """Get fuel efficiency for a specific vehicle."""
        vehicle = self._vehicle_lookup.get(vehicle_id, {})
        vehicle_type = vehicle.get('vehicle_type', 'van')
        return self.VEHICLE_FUEL_EFFICIENCY.get(vehicle_type, self.FUEL_EFFICIENCY_KM_PER_LITER)
    
    def _get_vehicle_speed(self, vehicle_id: str) -> float:
        """Get average speed for a specific vehicle in km/h."""
        vehicle = self._vehicle_lookup.get(vehicle_id, {})
        return vehicle.get('speed_kmh', 40.0)
    
    def calculate_route_metrics(self, routes: Dict[str, Any]) -> Dict[str, Any]:
        """
        Calculate comprehensive metrics for a routing solution.
        
        Args:
            routes: Routes dictionary from optimizer output
            
        Returns:
            Dictionary containing all calculated metrics:
                - total_distance_km: Total distance traveled
                - total_time_hours: Total time including travel and service
                - fuel_consumption_liters: Total fuel used
                - fuel_cost_inr: Total fuel cost in INR
                - co2_emissions_kg: Total CO2 emissions
                - vehicles_used: Number of vehicles with routes
                - points_served: Number of delivery points served
                - points_unserved: Number of unserved points
                - avg_utilization_percent: Average capacity utilization
                - cost_per_point: Average cost per delivery
                - avg_route_distance: Average distance per route
                - avg_stops_per_vehicle: Average stops per active vehicle
                - per_vehicle_metrics: Detailed per-vehicle breakdown
        """
        route_data = routes.get('routes', {})
        
        if not route_data:
            return self._empty_metrics()
        
        # Initialize totals
        total_distance = 0.0
        total_time_hours = 0.0
        total_fuel = 0.0
        total_stops = 0
        utilizations = []
        per_vehicle = []
        
        for vehicle_id, route_info in route_data.items():
            distance = route_info.get('total_distance_km', 0)
            stops = len(route_info.get('stops', []))
            demand = route_info.get('total_demand', 0)
            capacity = route_info.get('vehicle_capacity', 1)
            utilization = route_info.get('capacity_utilization', 0)
            
            # Get vehicle-specific parameters
            speed = self._get_vehicle_speed(vehicle_id)
            fuel_efficiency = self._get_vehicle_fuel_efficiency(vehicle_id)
            
            # Calculate time: travel time + service time
            travel_time_hours = distance / speed if speed > 0 else 0
            service_time_hours = (stops * self.time_per_stop_minutes) / 60
            route_time_hours = travel_time_hours + service_time_hours
            
            # Calculate fuel consumption
            fuel_liters = distance / fuel_efficiency if fuel_efficiency > 0 else 0
            
            # Accumulate totals
            total_distance += distance
            total_time_hours += route_time_hours
            total_fuel += fuel_liters
            total_stops += stops
            utilizations.append(utilization)
            
            # Store per-vehicle metrics
            per_vehicle.append({
                'vehicle_id': vehicle_id,
                'distance_km': round(distance, 2),
                'stops': stops,
                'time_hours': round(route_time_hours, 2),
                'fuel_liters': round(fuel_liters, 2),
                'fuel_cost_inr': round(fuel_liters * self.fuel_cost_per_liter, 2),
                'co2_kg': round(fuel_liters * self.CO2_KG_PER_LITER, 2),
                'demand_served': demand,
                'capacity': capacity,
                'utilization_percent': round(utilization, 1)
            })
        
        # Calculate derived metrics
        vehicles_used = len(route_data)
        points_unserved = len(routes.get('unassigned_points', []))
        points_served = len(self.delivery_points) - points_unserved
        
        avg_utilization = np.mean(utilizations) if utilizations else 0
        fuel_cost = total_fuel * self.fuel_cost_per_liter
        co2_emissions = total_fuel * self.CO2_KG_PER_LITER
        cost_per_point = fuel_cost / points_served if points_served > 0 else 0
        avg_route_distance = total_distance / vehicles_used if vehicles_used > 0 else 0
        avg_stops = total_stops / vehicles_used if vehicles_used > 0 else 0
        
        return {
            'total_distance_km': round(total_distance, 2),
            'total_time_hours': round(total_time_hours, 2),
            'fuel_consumption_liters': round(total_fuel, 2),
            'fuel_cost_inr': round(fuel_cost, 2),
            'co2_emissions_kg': round(co2_emissions, 2),
            'vehicles_used': vehicles_used,
            'points_served': points_served,
            'points_unserved': points_unserved,
            'total_stops': total_stops,
            'avg_utilization_percent': round(avg_utilization, 1),
            'cost_per_point': round(cost_per_point, 2),
            'avg_route_distance': round(avg_route_distance, 2),
            'avg_stops_per_vehicle': round(avg_stops, 1),
            'per_vehicle_metrics': per_vehicle,
            'computation_time_sec': routes.get('computation_time_sec', 0)
        }
    
    def _empty_metrics(self) -> Dict[str, Any]:
        """Return empty metrics structure."""
        return {
            'total_distance_km': 0,
            'total_time_hours': 0,
            'fuel_consumption_liters': 0,
            'fuel_cost_inr': 0,
            'co2_emissions_kg': 0,
            'vehicles_used': 0,
            'points_served': 0,
            'points_unserved': len(self.delivery_points),
            'total_stops': 0,
            'avg_utilization_percent': 0,
            'cost_per_point': 0,
            'avg_route_distance': 0,
            'avg_stops_per_vehicle': 0,
            'per_vehicle_metrics': [],
            'computation_time_sec': 0
        }
    
    def calculate_savings(
        self,
        baseline_metrics: Dict[str, Any],
        optimized_metrics: Dict[str, Any]
    ) -> Dict[str, Any]:
        """
        Calculate savings between baseline and optimized solutions.
        
        Args:
            baseline_metrics: Metrics from baseline solution
            optimized_metrics: Metrics from optimized solution
            
        Returns:
            Dictionary containing all savings metrics:
                - distance_saved_km: Absolute distance reduction
                - distance_saved_percent: Percentage distance reduction
                - time_saved_hours: Time saved
                - fuel_saved_liters: Fuel saved
                - cost_saved_inr: Cost savings in INR
                - co2_saved_kg: CO2 emissions avoided
                - vehicles_saved: Reduction in vehicles used
                - roi_percent: Return on investment
        """
        # Extract values
        base_dist = baseline_metrics.get('total_distance_km', 0)
        opt_dist = optimized_metrics.get('total_distance_km', 0)
        
        base_time = baseline_metrics.get('total_time_hours', 0)
        opt_time = optimized_metrics.get('total_time_hours', 0)
        
        base_fuel = baseline_metrics.get('fuel_consumption_liters', 0)
        opt_fuel = optimized_metrics.get('fuel_consumption_liters', 0)
        
        base_cost = baseline_metrics.get('fuel_cost_inr', 0)
        opt_cost = optimized_metrics.get('fuel_cost_inr', 0)
        
        base_co2 = baseline_metrics.get('co2_emissions_kg', 0)
        opt_co2 = optimized_metrics.get('co2_emissions_kg', 0)
        
        base_vehicles = baseline_metrics.get('vehicles_used', 0)
        opt_vehicles = optimized_metrics.get('vehicles_used', 0)
        
        # Calculate savings
        distance_saved = base_dist - opt_dist
        distance_saved_pct = (distance_saved / base_dist * 100) if base_dist > 0 else 0
        
        time_saved = base_time - opt_time
        time_saved_pct = (time_saved / base_time * 100) if base_time > 0 else 0
        
        fuel_saved = base_fuel - opt_fuel
        fuel_saved_pct = (fuel_saved / base_fuel * 100) if base_fuel > 0 else 0
        
        cost_saved = base_cost - opt_cost
        cost_saved_pct = (cost_saved / base_cost * 100) if base_cost > 0 else 0
        
        co2_saved = base_co2 - opt_co2
        co2_saved_pct = (co2_saved / base_co2 * 100) if base_co2 > 0 else 0
        
        vehicles_saved = base_vehicles - opt_vehicles
        
        # Calculate ROI (assuming optimization cost is negligible)
        roi = cost_saved_pct  # Simplified ROI
        
        return {
            'distance_saved_km': round(distance_saved, 2),
            'distance_saved_percent': round(distance_saved_pct, 1),
            'time_saved_hours': round(time_saved, 2),
            'time_saved_percent': round(time_saved_pct, 1),
            'fuel_saved_liters': round(fuel_saved, 2),
            'fuel_saved_percent': round(fuel_saved_pct, 1),
            'cost_saved_inr': round(cost_saved, 2),
            'cost_saved_percent': round(cost_saved_pct, 1),
            'co2_saved_kg': round(co2_saved, 2),
            'co2_saved_percent': round(co2_saved_pct, 1),
            'vehicles_saved': vehicles_saved,
            'roi_percent': round(roi, 1),
            'baseline_total': baseline_metrics,
            'optimized_total': optimized_metrics
        }
    
    def get_vehicle_utilization(self, routes: Dict[str, Any]) -> pd.DataFrame:
        """
        Get detailed utilization statistics per vehicle.
        
        Args:
            routes: Routes dictionary from optimizer
            
        Returns:
            DataFrame with columns:
                - vehicle_id: Vehicle identifier
                - vehicle_type: Type of vehicle
                - stops: Number of stops
                - distance_km: Route distance
                - demand_served: Total demand served
                - capacity: Vehicle capacity
                - utilization_percent: Capacity utilization
                - status: Utilization status (Low/Medium/High/Full)
        """
        data = []
        
        for vehicle_id, route_info in routes.get('routes', {}).items():
            vehicle = self._vehicle_lookup.get(vehicle_id, {})
            utilization = route_info.get('capacity_utilization', 0)
            
            # Determine utilization status
            if utilization >= 90:
                status = 'Full'
            elif utilization >= 70:
                status = 'High'
            elif utilization >= 40:
                status = 'Medium'
            else:
                status = 'Low'
            
            data.append({
                'vehicle_id': vehicle_id,
                'vehicle_type': vehicle.get('vehicle_type', 'unknown'),
                'stops': len(route_info.get('stops', [])),
                'distance_km': route_info.get('total_distance_km', 0),
                'demand_served': route_info.get('total_demand', 0),
                'capacity': route_info.get('vehicle_capacity', 0),
                'utilization_percent': utilization,
                'status': status
            })
        
        return pd.DataFrame(data)
    
    def get_time_breakdown(self, routes: Dict[str, Any]) -> pd.DataFrame:
        """
        Get time breakdown for each vehicle.
        
        Args:
            routes: Routes dictionary
            
        Returns:
            DataFrame with travel time and service time breakdown
        """
        data = []
        
        for vehicle_id, route_info in routes.get('routes', {}).items():
            distance = route_info.get('total_distance_km', 0)
            stops = len(route_info.get('stops', []))
            
            speed = self._get_vehicle_speed(vehicle_id)
            
            travel_time = distance / speed if speed > 0 else 0
            service_time = (stops * self.time_per_stop_minutes) / 60
            
            data.append({
                'vehicle_id': vehicle_id,
                'travel_time_hours': round(travel_time, 2),
                'service_time_hours': round(service_time, 2),
                'total_time_hours': round(travel_time + service_time, 2),
                'travel_percent': round(travel_time / (travel_time + service_time) * 100, 1) if (travel_time + service_time) > 0 else 0
            })
        
        return pd.DataFrame(data)


class MetricsVisualizer:
    """
    Plotly visualization generator for route metrics.
    
    Creates professional, interactive visualizations for comparing
    route optimization results and displaying KPIs.
    
    Attributes:
        colors: Color scheme for visualizations
        
    Example:
        >>> viz = MetricsVisualizer()
        >>> fig = viz.create_comparison_bar(baseline_metrics, optimized_metrics)
        >>> fig.show()
    """
    
    def __init__(self):
        """Initialize the visualizer with default color scheme."""
        self.colors = {
            'baseline': '#EF553B',      # Red
            'optimized': '#00CC96',     # Green
            'primary': '#636EFA',       # Blue
            'secondary': '#AB63FA',     # Purple
            'warning': '#FFA15A',       # Orange
            'info': '#19D3F3',          # Cyan
            'neutral': '#B6B6B6',       # Gray
        }
        
        # Consistent layout template
        self.layout_template = 'plotly_white'
        
        # Color palette for multiple series
        self.palette = px.colors.qualitative.Set2
        
    def create_comparison_bar(
        self,
        baseline_metrics: Dict[str, Any],
        optimized_metrics: Dict[str, Any],
        title: str = "Baseline vs Optimized Comparison"
    ) -> go.Figure:
        """
        Create bar chart comparing key metrics between baseline and optimized.
        
        Args:
            baseline_metrics: Baseline solution metrics
            optimized_metrics: Optimized solution metrics
            title: Chart title
            
        Returns:
            Plotly Figure object
        """
        # Prepare data
        metrics = ['Distance (km)', 'Time (hours)', 'Fuel (L)', 'Cost (₹)', 'CO2 (kg)']
        baseline_values = [
            baseline_metrics.get('total_distance_km', 0),
            baseline_metrics.get('total_time_hours', 0),
            baseline_metrics.get('fuel_consumption_liters', 0),
            baseline_metrics.get('fuel_cost_inr', 0) / 100,  # Scale for readability
            baseline_metrics.get('co2_emissions_kg', 0)
        ]
        optimized_values = [
            optimized_metrics.get('total_distance_km', 0),
            optimized_metrics.get('total_time_hours', 0),
            optimized_metrics.get('fuel_consumption_liters', 0),
            optimized_metrics.get('fuel_cost_inr', 0) / 100,
            optimized_metrics.get('co2_emissions_kg', 0)
        ]
        
        fig = go.Figure()
        
        # Add baseline bars
        fig.add_trace(go.Bar(
            name='Baseline',
            x=metrics,
            y=baseline_values,
            marker_color=self.colors['baseline'],
            text=[f'{v:.1f}' for v in baseline_values],
            textposition='outside',
            hovertemplate='<b>%{x}</b><br>Baseline: %{y:.2f}<extra></extra>'
        ))
        
        # Add optimized bars
        fig.add_trace(go.Bar(
            name='Optimized',
            x=metrics,
            y=optimized_values,
            marker_color=self.colors['optimized'],
            text=[f'{v:.1f}' for v in optimized_values],
            textposition='outside',
            hovertemplate='<b>%{x}</b><br>Optimized: %{y:.2f}<extra></extra>'
        ))
        
        fig.update_layout(
            title={
                'text': title,
                'font': {'size': 20}
            },
            barmode='group',
            template=self.layout_template,
            legend=dict(
                orientation='h',
                yanchor='bottom',
                y=1.02,
                xanchor='right',
                x=1
            ),
            xaxis_title='Metric',
            yaxis_title='Value',
            height=450,
            margin=dict(t=80)
        )
        
        # Add note about cost scaling
        fig.add_annotation(
            text="*Cost shown in ₹100s",
            xref="paper", yref="paper",
            x=0.01, y=-0.12,
            showarrow=False,
            font=dict(size=10, color='gray')
        )
        
        return fig
    
    def create_savings_gauge(
        self,
        savings: Dict[str, Any],
        metric: str = 'distance',
        title: str = None
    ) -> go.Figure:
        """
        Create gauge chart showing percentage savings.
        
        Args:
            savings: Savings dictionary from calculate_savings
            metric: Which metric to show ('distance', 'cost', 'fuel', 'co2')
            title: Optional custom title
            
        Returns:
            Plotly Figure object
        """
        metric_map = {
            'distance': ('distance_saved_percent', 'Distance Savings'),
            'cost': ('cost_saved_percent', 'Cost Savings'),
            'fuel': ('fuel_saved_percent', 'Fuel Savings'),
            'co2': ('co2_saved_percent', 'CO2 Reduction'),
            'time': ('time_saved_percent', 'Time Savings')
        }
        
        key, default_title = metric_map.get(metric, ('distance_saved_percent', 'Savings'))
        value = savings.get(key, 0)
        title = title or default_title
        
        # Determine color based on value
        if value >= 20:
            bar_color = '#00CC96'  # Green
        elif value >= 10:
            bar_color = '#FFA15A'  # Orange
        else:
            bar_color = '#EF553B'  # Red
        
        fig = go.Figure(go.Indicator(
            mode="gauge+number+delta",
            value=value,
            title={'text': title, 'font': {'size': 18}},
            number={'suffix': '%', 'font': {'size': 36}},
            delta={'reference': 0, 'increasing': {'color': 'green'}},
            gauge={
                'axis': {'range': [0, 50], 'tickwidth': 1},
                'bar': {'color': bar_color},
                'bgcolor': 'white',
                'borderwidth': 2,
                'bordercolor': 'gray',
                'steps': [
                    {'range': [0, 10], 'color': '#ffebee'},
                    {'range': [10, 20], 'color': '#fff3e0'},
                    {'range': [20, 50], 'color': '#e8f5e9'}
                ],
                'threshold': {
                    'line': {'color': 'black', 'width': 4},
                    'thickness': 0.75,
                    'value': value
                }
            }
        ))
        
        fig.update_layout(
            template=self.layout_template,
            height=300,
            margin=dict(t=80, b=20, l=30, r=30)
        )
        
        return fig
    
    def create_utilization_pie(
        self,
        utilization_df: pd.DataFrame,
        title: str = "Vehicle Utilization Distribution"
    ) -> go.Figure:
        """
        Create pie chart showing vehicle utilization distribution.
        
        Args:
            utilization_df: DataFrame from get_vehicle_utilization
            title: Chart title
            
        Returns:
            Plotly Figure object
        """
        if utilization_df.empty:
            fig = go.Figure()
            fig.add_annotation(
                text="No data available",
                xref="paper", yref="paper",
                x=0.5, y=0.5, showarrow=False
            )
            return fig
        
        # Group by utilization status
        status_counts = utilization_df['status'].value_counts()
        
        colors_map = {
            'Full': '#00CC96',
            'High': '#636EFA',
            'Medium': '#FFA15A',
            'Low': '#EF553B'
        }
        
        colors = [colors_map.get(status, '#B6B6B6') for status in status_counts.index]
        
        fig = go.Figure(data=[go.Pie(
            labels=status_counts.index,
            values=status_counts.values,
            hole=0.4,
            marker_colors=colors,
            textinfo='label+percent+value',
            textposition='outside',
            hovertemplate='<b>%{label}</b><br>Vehicles: %{value}<br>Percentage: %{percent}<extra></extra>'
        )])
        
        fig.update_layout(
            title={
                'text': title,
                'font': {'size': 18}
            },
            template=self.layout_template,
            height=400,
            annotations=[dict(
                text='Utilization',
                x=0.5, y=0.5,
                font_size=14,
                showarrow=False
            )]
        )
        
        return fig
    
    def create_route_distance_chart(
        self,
        routes: Dict[str, Any],
        title: str = "Distance per Vehicle"
    ) -> go.Figure:
        """
        Create bar chart showing distance traveled by each vehicle.
        
        Args:
            routes: Routes dictionary from optimizer
            title: Chart title
            
        Returns:
            Plotly Figure object
        """
        route_data = routes.get('routes', {})
        
        if not route_data:
            fig = go.Figure()
            fig.add_annotation(
                text="No route data available",
                xref="paper", yref="paper",
                x=0.5, y=0.5, showarrow=False
            )
            return fig
        
        # Extract data
        vehicles = list(route_data.keys())
        distances = [route_data[v].get('total_distance_km', 0) for v in vehicles]
        stops = [len(route_data[v].get('stops', [])) for v in vehicles]
        utilizations = [route_data[v].get('capacity_utilization', 0) for v in vehicles]
        
        # Sort by distance
        sorted_data = sorted(zip(vehicles, distances, stops, utilizations), 
                            key=lambda x: x[1], reverse=True)
        vehicles, distances, stops, utilizations = zip(*sorted_data)
        
        # Color by utilization
        colors = [
            '#00CC96' if u >= 80 else '#636EFA' if u >= 50 else '#FFA15A' if u >= 30 else '#EF553B'
            for u in utilizations
        ]
        
        fig = go.Figure()
        
        fig.add_trace(go.Bar(
            x=list(vehicles),
            y=list(distances),
            marker_color=colors,
            text=[f'{d:.1f} km<br>{s} stops' for d, s in zip(distances, stops)],
            textposition='outside',
            hovertemplate='<b>%{x}</b><br>Distance: %{y:.1f} km<br>Utilization: %{customdata:.1f}%<extra></extra>',
            customdata=list(utilizations)
        ))
        
        fig.update_layout(
            title={
                'text': title,
                'font': {'size': 18}
            },
            template=self.layout_template,
            xaxis_title='Vehicle',
            yaxis_title='Distance (km)',
            height=450,
            xaxis={'tickangle': -45}
        )
        
        # Add color legend
        fig.add_annotation(
            text="Color: 🟢 High util. | 🔵 Medium | 🟠 Low | 🔴 Very low",
            xref="paper", yref="paper",
            x=0.5, y=-0.2,
            showarrow=False,
            font=dict(size=10, color='gray')
        )
        
        return fig
    
    def create_cumulative_distance_chart(
        self,
        routes: Dict[str, Any],
        title: str = "Cumulative Distance by Vehicle"
    ) -> go.Figure:
        """
        Create line chart showing cumulative distance contribution.
        
        Args:
            routes: Routes dictionary
            title: Chart title
            
        Returns:
            Plotly Figure object
        """
        route_data = routes.get('routes', {})
        
        if not route_data:
            fig = go.Figure()
            fig.add_annotation(text="No data", x=0.5, y=0.5, showarrow=False)
            return fig
        
        # Sort vehicles by distance
        sorted_vehicles = sorted(
            route_data.items(),
            key=lambda x: x[1].get('total_distance_km', 0),
            reverse=True
        )
        
        vehicles = [v[0] for v in sorted_vehicles]
        distances = [v[1].get('total_distance_km', 0) for v in sorted_vehicles]
        cumulative = np.cumsum(distances)
        
        fig = go.Figure()
        
        # Add cumulative line
        fig.add_trace(go.Scatter(
            x=list(range(1, len(vehicles) + 1)),
            y=cumulative,
            mode='lines+markers',
            name='Cumulative Distance',
            line=dict(color=self.colors['primary'], width=3),
            marker=dict(size=10),
            hovertemplate='Vehicles: %{x}<br>Cumulative: %{y:.1f} km<extra></extra>'
        ))
        
        # Add individual bar
        fig.add_trace(go.Bar(
            x=list(range(1, len(vehicles) + 1)),
            y=distances,
            name='Individual Distance',
            marker_color=self.colors['optimized'],
            opacity=0.6,
            hovertemplate='%{customdata}<br>Distance: %{y:.1f} km<extra></extra>',
            customdata=vehicles
        ))
        
        fig.update_layout(
            title={'text': title, 'font': {'size': 18}},
            template=self.layout_template,
            xaxis_title='Vehicle Rank',
            yaxis_title='Distance (km)',
            height=400,
            legend=dict(orientation='h', y=1.1),
            barmode='overlay'
        )
        
        return fig
    
    def create_summary_table(
        self,
        baseline_metrics: Dict[str, Any],
        optimized_metrics: Dict[str, Any],
        savings: Dict[str, Any]
    ) -> go.Figure:
        """
        Create summary table comparing all metrics.
        
        Args:
            baseline_metrics: Baseline metrics
            optimized_metrics: Optimized metrics
            savings: Savings calculations
            
        Returns:
            Plotly Figure with table
        """
        metrics = [
            'Total Distance (km)',
            'Total Time (hours)',
            'Fuel Consumption (L)',
            'Fuel Cost (₹)',
            'CO2 Emissions (kg)',
            'Vehicles Used',
            'Points Served',
            'Avg Utilization (%)',
            'Cost per Point (₹)'
        ]
        
        baseline_values = [
            f"{baseline_metrics.get('total_distance_km', 0):,.1f}",
            f"{baseline_metrics.get('total_time_hours', 0):,.1f}",
            f"{baseline_metrics.get('fuel_consumption_liters', 0):,.1f}",
            f"₹{baseline_metrics.get('fuel_cost_inr', 0):,.0f}",
            f"{baseline_metrics.get('co2_emissions_kg', 0):,.1f}",
            f"{baseline_metrics.get('vehicles_used', 0)}",
            f"{baseline_metrics.get('points_served', 0)}",
            f"{baseline_metrics.get('avg_utilization_percent', 0):.1f}%",
            f"₹{baseline_metrics.get('cost_per_point', 0):,.1f}"
        ]
        
        optimized_values = [
            f"{optimized_metrics.get('total_distance_km', 0):,.1f}",
            f"{optimized_metrics.get('total_time_hours', 0):,.1f}",
            f"{optimized_metrics.get('fuel_consumption_liters', 0):,.1f}",
            f"₹{optimized_metrics.get('fuel_cost_inr', 0):,.0f}",
            f"{optimized_metrics.get('co2_emissions_kg', 0):,.1f}",
            f"{optimized_metrics.get('vehicles_used', 0)}",
            f"{optimized_metrics.get('points_served', 0)}",
            f"{optimized_metrics.get('avg_utilization_percent', 0):.1f}%",
            f"₹{optimized_metrics.get('cost_per_point', 0):,.1f}"
        ]
        
        savings_values = [
            f"{savings.get('distance_saved_percent', 0):.1f}%",
            f"{savings.get('time_saved_percent', 0):.1f}%",
            f"{savings.get('fuel_saved_percent', 0):.1f}%",
            f"{savings.get('cost_saved_percent', 0):.1f}%",
            f"{savings.get('co2_saved_percent', 0):.1f}%",
            f"{savings.get('vehicles_saved', 0)}",
            "-",
            "-",
            "-"
        ]
        
        # Color cells based on savings (green for improvement)
        savings_colors = []
        for s in [
            savings.get('distance_saved_percent', 0),
            savings.get('time_saved_percent', 0),
            savings.get('fuel_saved_percent', 0),
            savings.get('cost_saved_percent', 0),
            savings.get('co2_saved_percent', 0),
            savings.get('vehicles_saved', 0),
            0, 0, 0
        ]:
            if s > 5:
                savings_colors.append('#c8e6c9')  # Light green
            elif s > 0:
                savings_colors.append('#fff9c4')  # Light yellow
            else:
                savings_colors.append('white')
        
        fig = go.Figure(data=[go.Table(
            header=dict(
                values=['<b>Metric</b>', '<b>Baseline</b>', '<b>Optimized</b>', '<b>Savings</b>'],
                fill_color='#667eea',
                font=dict(color='white', size=13),
                align='left',
                height=35
            ),
            cells=dict(
                values=[metrics, baseline_values, optimized_values, savings_values],
                fill_color=[
                    'white',
                    ['#ffebee'] * len(metrics),
                    ['#e8f5e9'] * len(metrics),
                    savings_colors
                ],
                font=dict(size=12),
                align=['left', 'right', 'right', 'center'],
                height=30
            )
        )])
        
        fig.update_layout(
            title={'text': 'Metrics Summary', 'font': {'size': 18}},
            template=self.layout_template,
            height=450,
            margin=dict(t=60, b=20)
        )
        
        return fig
    
    def create_cost_breakdown_chart(
        self,
        metrics: Dict[str, Any],
        title: str = "Cost Breakdown by Vehicle"
    ) -> go.Figure:
        """
        Create stacked bar chart showing cost breakdown.
        
        Args:
            metrics: Metrics dictionary with per_vehicle_metrics
            title: Chart title
            
        Returns:
            Plotly Figure object
        """
        per_vehicle = metrics.get('per_vehicle_metrics', [])
        
        if not per_vehicle:
            fig = go.Figure()
            fig.add_annotation(text="No data", x=0.5, y=0.5, showarrow=False)
            return fig
        
        df = pd.DataFrame(per_vehicle)
        df = df.sort_values('fuel_cost_inr', ascending=False)
        
        fig = go.Figure()
        
        fig.add_trace(go.Bar(
            name='Fuel Cost',
            x=df['vehicle_id'],
            y=df['fuel_cost_inr'],
            marker_color=self.colors['warning'],
            hovertemplate='<b>%{x}</b><br>Fuel Cost: ₹%{y:.0f}<extra></extra>'
        ))
        
        fig.update_layout(
            title={'text': title, 'font': {'size': 18}},
            template=self.layout_template,
            xaxis_title='Vehicle',
            yaxis_title='Cost (₹)',
            height=400,
            xaxis={'tickangle': -45}
        )
        
        return fig
    
    def create_emissions_chart(
        self,
        baseline_metrics: Dict[str, Any],
        optimized_metrics: Dict[str, Any],
        title: str = "Environmental Impact"
    ) -> go.Figure:
        """
        Create chart showing CO2 emissions comparison.
        
        Args:
            baseline_metrics: Baseline metrics
            optimized_metrics: Optimized metrics
            title: Chart title
            
        Returns:
            Plotly Figure object
        """
        base_co2 = baseline_metrics.get('co2_emissions_kg', 0)
        opt_co2 = optimized_metrics.get('co2_emissions_kg', 0)
        saved_co2 = base_co2 - opt_co2
        
        fig = make_subplots(
            rows=1, cols=2,
            specs=[[{'type': 'bar'}, {'type': 'indicator'}]],
            column_widths=[0.6, 0.4]
        )
        
        # Bar chart
        fig.add_trace(
            go.Bar(
                x=['Baseline', 'Optimized'],
                y=[base_co2, opt_co2],
                marker_color=[self.colors['baseline'], self.colors['optimized']],
                text=[f'{base_co2:.1f} kg', f'{opt_co2:.1f} kg'],
                textposition='outside'
            ),
            row=1, col=1
        )
        
        # Indicator for saved emissions
        fig.add_trace(
            go.Indicator(
                mode="number+delta",
                value=saved_co2,
                title={'text': 'CO2 Saved (kg)', 'font': {'size': 14}},
                number={'font': {'size': 40, 'color': '#00CC96'}},
                delta={'reference': 0, 'relative': False}
            ),
            row=1, col=2
        )
        
        fig.update_layout(
            title={'text': title, 'font': {'size': 18}},
            template=self.layout_template,
            height=350,
            showlegend=False
        )
        
        fig.update_yaxes(title_text='CO2 Emissions (kg)', row=1, col=1)
        
        return fig
    
    def create_time_breakdown_chart(
        self,
        time_df: pd.DataFrame,
        title: str = "Time Breakdown by Vehicle"
    ) -> go.Figure:
        """
        Create stacked bar chart showing time breakdown.
        
        Args:
            time_df: DataFrame from get_time_breakdown
            title: Chart title
            
        Returns:
            Plotly Figure object
        """
        if time_df.empty:
            fig = go.Figure()
            fig.add_annotation(text="No data", x=0.5, y=0.5, showarrow=False)
            return fig
        
        time_df = time_df.sort_values('total_time_hours', ascending=False)
        
        fig = go.Figure()
        
        fig.add_trace(go.Bar(
            name='Travel Time',
            x=time_df['vehicle_id'],
            y=time_df['travel_time_hours'],
            marker_color=self.colors['primary'],
            hovertemplate='<b>%{x}</b><br>Travel: %{y:.2f} hours<extra></extra>'
        ))
        
        fig.add_trace(go.Bar(
            name='Service Time',
            x=time_df['vehicle_id'],
            y=time_df['service_time_hours'],
            marker_color=self.colors['secondary'],
            hovertemplate='<b>%{x}</b><br>Service: %{y:.2f} hours<extra></extra>'
        ))
        
        fig.update_layout(
            title={'text': title, 'font': {'size': 18}},
            template=self.layout_template,
            barmode='stack',
            xaxis_title='Vehicle',
            yaxis_title='Time (hours)',
            height=400,
            xaxis={'tickangle': -45},
            legend=dict(orientation='h', y=1.1)
        )
        
        return fig
    
    def create_kpi_cards(
        self,
        savings: Dict[str, Any]
    ) -> go.Figure:
        """
        Create KPI indicator cards for dashboard.
        
        Args:
            savings: Savings dictionary
            
        Returns:
            Plotly Figure with indicators
        """
        fig = make_subplots(
            rows=1, cols=4,
            specs=[[{'type': 'indicator'}] * 4],
            horizontal_spacing=0.05
        )
        
        # Distance savings
        fig.add_trace(
            go.Indicator(
                mode="number",
                value=savings.get('distance_saved_km', 0),
                title={'text': 'Distance Saved<br><span style="font-size:0.7em">km</span>'},
                number={'font': {'size': 36, 'color': '#00CC96'}, 'suffix': ' km'}
            ),
            row=1, col=1
        )
        
        # Cost savings
        fig.add_trace(
            go.Indicator(
                mode="number",
                value=savings.get('cost_saved_inr', 0),
                title={'text': 'Cost Saved<br><span style="font-size:0.7em">INR</span>'},
                number={'font': {'size': 36, 'color': '#636EFA'}, 'prefix': '₹', 'valueformat': ',.0f'}
            ),
            row=1, col=2
        )
        
        # CO2 reduction
        fig.add_trace(
            go.Indicator(
                mode="number",
                value=savings.get('co2_saved_kg', 0),
                title={'text': 'CO2 Reduced<br><span style="font-size:0.7em">kg</span>'},
                number={'font': {'size': 36, 'color': '#00CC96'}, 'suffix': ' kg'}
            ),
            row=1, col=3
        )
        
        # ROI
        fig.add_trace(
            go.Indicator(
                mode="number",
                value=savings.get('roi_percent', 0),
                title={'text': 'Savings<br><span style="font-size:0.7em">%</span>'},
                number={'font': {'size': 36, 'color': '#AB63FA'}, 'suffix': '%'}
            ),
            row=1, col=4
        )
        
        fig.update_layout(
            template=self.layout_template,
            height=180,
            margin=dict(t=60, b=20, l=20, r=20)
        )
        
        return fig
    
    def create_dashboard(
        self,
        baseline_metrics: Dict[str, Any],
        optimized_metrics: Dict[str, Any],
        savings: Dict[str, Any],
        routes: Optional[Dict[str, Any]] = None,
        utilization_df: Optional[pd.DataFrame] = None,
        time_df: Optional[pd.DataFrame] = None
    ) -> Dict[str, go.Figure]:
        """
        Create all dashboard figures.
        
        Args:
            baseline_metrics: Baseline metrics
            optimized_metrics: Optimized metrics
            savings: Savings calculations
            routes: Routes dictionary (for route-specific charts)
            utilization_df: Utilization DataFrame
            time_df: Time breakdown DataFrame
            
        Returns:
            Dictionary of figure name to Plotly Figure
        """
        figures = {}
        
        # KPI Cards
        figures['kpi_cards'] = self.create_kpi_cards(savings)
        
        # Comparison bar chart
        figures['comparison_bar'] = self.create_comparison_bar(
            baseline_metrics, optimized_metrics
        )
        
        # Summary table
        figures['summary_table'] = self.create_summary_table(
            baseline_metrics, optimized_metrics, savings
        )
        
        # Savings gauges
        figures['distance_gauge'] = self.create_savings_gauge(savings, 'distance')
        figures['cost_gauge'] = self.create_savings_gauge(savings, 'cost')
        figures['co2_gauge'] = self.create_savings_gauge(savings, 'co2')
        
        # Environmental impact
        figures['emissions_chart'] = self.create_emissions_chart(
            baseline_metrics, optimized_metrics
        )
        
        # Route-specific charts
        if routes:
            figures['route_distance'] = self.create_route_distance_chart(routes)
            figures['cumulative_distance'] = self.create_cumulative_distance_chart(routes)
        
        # Utilization
        if utilization_df is not None and not utilization_df.empty:
            figures['utilization_pie'] = self.create_utilization_pie(utilization_df)
        
        # Time breakdown
        if time_df is not None and not time_df.empty:
            figures['time_breakdown'] = self.create_time_breakdown_chart(time_df)
        
        # Cost breakdown
        if 'per_vehicle_metrics' in optimized_metrics:
            figures['cost_breakdown'] = self.create_cost_breakdown_chart(optimized_metrics)
        
        return figures


def main():
    """
    Main function demonstrating metrics calculation and visualization.
    """
    # Import dependencies
    try:
        from data_generator import LogisticsDataGenerator
    except ImportError:
        print("Error: data_generator.py not found.")
        return
    
    print("=" * 70)
    print("   Route Metrics & Visualization Demo")
    print("   Using Plotly Interactive Charts")
    print("=" * 70)
    print()
    
    # Generate test data
    print("Generating test data...")
    generator = LogisticsDataGenerator(seed=42)
    data = generator.generate_all()
    
    # Create baseline solution (nearest neighbor)
    print("Creating baseline solution...")
    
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
            
            routes[vehicle_id] = {
                'stops': stops,
                'total_distance_km': round(route_dist, 2),
                'total_demand': route_demand,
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
    
    # Simulate optimized solution (15% better)
    optimized_routes = {}
    for veh_id, route in baseline['routes'].items():
        optimized_routes[veh_id] = {
            **route,
            'total_distance_km': round(route['total_distance_km'] * 0.85, 2)
        }
    
    optimized = {
        'routes': optimized_routes,
        'total_distance': round(baseline['total_distance'] * 0.85, 2),
        'total_vehicles_used': baseline['total_vehicles_used'],
        'unassigned_points': baseline['unassigned_points'],
        'computation_time_sec': 5.0
    }
    
    print(f"Baseline: {baseline['total_distance']:.2f} km")
    print(f"Optimized: {optimized['total_distance']:.2f} km (simulated)")
    print()
    
    # Calculate metrics
    print("Calculating metrics...")
    calc = MetricsCalculator(data['delivery_points'], data['vehicles'])
    
    baseline_metrics = calc.calculate_route_metrics(baseline)
    optimized_metrics = calc.calculate_route_metrics(optimized)
    savings = calc.calculate_savings(baseline_metrics, optimized_metrics)
    
    print()
    print("=" * 70)
    print("METRICS SUMMARY")
    print("=" * 70)
    print(f"Distance Saved: {savings['distance_saved_km']:.1f} km ({savings['distance_saved_percent']:.1f}%)")
    print(f"Time Saved: {savings['time_saved_hours']:.1f} hours ({savings['time_saved_percent']:.1f}%)")
    print(f"Fuel Saved: {savings['fuel_saved_liters']:.1f} L ({savings['fuel_saved_percent']:.1f}%)")
    print(f"Cost Saved: ₹{savings['cost_saved_inr']:.0f} ({savings['cost_saved_percent']:.1f}%)")
    print(f"CO2 Reduced: {savings['co2_saved_kg']:.1f} kg ({savings['co2_saved_percent']:.1f}%)")
    print(f"Vehicles Saved: {savings['vehicles_saved']}")
    print("=" * 70)
    
    # Get additional data
    utilization_df = calc.get_vehicle_utilization(optimized)
    time_df = calc.get_time_breakdown(optimized)
    
    print(f"\nUtilization Summary:")
    print(utilization_df['status'].value_counts().to_string())
    
    # Create visualizations
    print("\nCreating visualizations...")
    viz = MetricsVisualizer()
    
    figures = viz.create_dashboard(
        baseline_metrics,
        optimized_metrics,
        savings,
        routes=optimized,
        utilization_df=utilization_df,
        time_df=time_df
    )
    
    print(f"\nCreated {len(figures)} dashboard figures:")
    for name in figures.keys():
        print(f"  - {name}")
    
    # Save figures as HTML (optional)
    print("\nSaving figures...")
    for name, fig in figures.items():
        filename = f"chart_{name}.html"
        fig.write_html(filename)
        print(f"  Saved: {filename}")
    
    print()
    print("=" * 70)
    print("✅ Metrics calculation and visualization complete!")
    print("=" * 70)
    
    return figures, baseline_metrics, optimized_metrics, savings


if __name__ == "__main__":
    main()