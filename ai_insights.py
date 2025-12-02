"""
AI-Powered Route Insights Module using LiteLLM

This module provides natural language explanations and intelligent insights
for Vehicle Routing Problem solutions using LLM capabilities through LiteLLM.

Features:
- Natural language route summaries
- Optimization savings explanations
- AI-generated recommendations
- Interactive Q&A about routes
- Multi-model support (OpenAI, Anthropic, etc.)
- Graceful fallbacks when API unavailable

Author: Claude
Version: 1.0.0
"""

import os
from typing import Dict, Optional, List, Any, Tuple
import json
from dataclasses import dataclass
from enum import Enum
import re

# Try to import LiteLLM
try:
    from litellm import completion
    LITELLM_AVAILABLE = True
except ImportError:
    LITELLM_AVAILABLE = False
    completion = None

# Try to import pandas
try:
    import pandas as pd
    PANDAS_AVAILABLE = True
except ImportError:
    PANDAS_AVAILABLE = False
    pd = None


class InsightType(Enum):
    """Types of AI insights that can be generated."""
    SUMMARY = "summary"
    SAVINGS_EXPLANATION = "savings_explanation"
    RECOMMENDATIONS = "recommendations"
    QA = "question_answer"
    EXECUTIVE_BRIEF = "executive_brief"


@dataclass
class PromptTemplate:
    """Container for prompt templates."""
    system: str
    user: str


class PromptLibrary:
    """
    Library of optimized prompts for route explanation tasks.
    
    Each prompt is carefully designed to:
    - Provide clear context about the VRP domain
    - Structure data efficiently for the model
    - Request specific, actionable outputs
    """
    
    ROUTE_SUMMARY = PromptTemplate(
        system="""You are an expert logistics analyst providing clear, professional 
summaries of delivery route optimization results. Your explanations should be:
- Concise and business-focused
- Highlight key metrics and improvements
- Use simple language avoiding technical jargon
- Include specific numbers and percentages
- Be encouraging about achieved savings""",
        
        user="""Analyze this delivery route optimization and provide a professional summary.

BASELINE (Before Optimization):
- Total Distance: {baseline_distance:.1f} km
- Vehicles Used: {baseline_vehicles}
- Total Time: {baseline_time:.1f} hours
- Fuel Cost: ₹{baseline_cost:,.0f}

OPTIMIZED (After Optimization):
- Total Distance: {optimized_distance:.1f} km  
- Vehicles Used: {optimized_vehicles}
- Total Time: {optimized_time:.1f} hours
- Fuel Cost: ₹{optimized_cost:,.0f}

SAVINGS ACHIEVED:
- Distance Saved: {distance_saved:.1f} km ({distance_saved_pct:.1f}%)
- Cost Saved: ₹{cost_saved:,.0f} ({cost_saved_pct:.1f}%)
- CO2 Reduced: {co2_saved:.1f} kg
- Time Saved: {time_saved:.1f} hours

Total Delivery Points: {total_points}
Points Successfully Assigned: {points_served}

Provide a 3-4 paragraph summary that:
1. States the key achievement (distance/cost reduction)
2. Explains the efficiency gains
3. Mentions environmental benefits
4. Concludes with business impact"""
    )
    
    SAVINGS_EXPLANATION = PromptTemplate(
        system="""You are a logistics optimization expert explaining route improvements 
to business stakeholders. Focus on WHY the optimized routes are better, using 
clear cause-and-effect reasoning.""",
        
        user="""Explain why the optimized delivery routes are more efficient than the baseline.

KEY METRICS:
- Baseline Distance: {baseline_distance:.1f} km → Optimized: {optimized_distance:.1f} km
- Distance Reduction: {distance_saved_pct:.1f}%
- Vehicles: {baseline_vehicles} → {optimized_vehicles}
- Average Route Length: {avg_baseline_route:.1f} km → {avg_optimized_route:.1f} km
- Average Vehicle Utilization: {baseline_util:.1f}% → {optimized_util:.1f}%

ROUTE CHARACTERISTICS:
{route_summary}

Explain in 2-3 paragraphs:
1. What optimization techniques likely achieved these savings
2. How vehicle consolidation and route sequencing improved efficiency
3. The relationship between better utilization and cost savings"""
    )
    
    RECOMMENDATIONS = PromptTemplate(
        system="""You are a senior logistics consultant providing actionable 
recommendations for further improving delivery operations. Be specific, practical,
and prioritize suggestions by impact.""",
        
        user="""Based on this delivery route analysis, suggest further improvements.

CURRENT PERFORMANCE:
- Total Distance: {total_distance:.1f} km
- Vehicles Used: {vehicles_used}
- Average Utilization: {avg_utilization:.1f}%
- Unassigned Points: {unassigned_count}
- Average Stops per Vehicle: {avg_stops:.1f}

VEHICLE UTILIZATION BREAKDOWN:
{utilization_breakdown}

ROUTE DETAILS:
{route_details}

TIME CONSTRAINTS:
- Delivery Window: {time_window}
- Average Service Time: 5 minutes per stop

Provide 4-5 specific, actionable recommendations covering:
1. Fleet optimization (vehicle mix, capacity adjustments)
2. Route sequencing improvements  
3. Time window management
4. Operational efficiency (loading, scheduling)
5. Technology or process improvements

For each recommendation, estimate potential impact (High/Medium/Low)."""
    )
    
    QUESTION_ANSWER = PromptTemplate(
        system="""You are a helpful logistics analyst answering questions about 
delivery routes. Use the provided data to give accurate, specific answers.
If you cannot answer from the data, say so clearly.""",
        
        user="""Answer this question about the delivery routes:

QUESTION: {question}

ROUTE DATA:
{route_context}

DELIVERY POINT DATA:
{point_context}

SUMMARY STATISTICS:
- Total Distance: {total_distance:.1f} km
- Total Vehicles: {total_vehicles}
- Total Points: {total_points}
- Average Utilization: {avg_utilization:.1f}%

Provide a clear, direct answer using specific data from above. 
If the question cannot be answered from the available data, explain what 
additional information would be needed."""
    )
    
    EXECUTIVE_BRIEF = PromptTemplate(
        system="""You are preparing an executive briefing on delivery optimization 
results. Be concise, focus on business value, and use bullet points for clarity.""",
        
        user="""Create a brief executive summary of this route optimization project.

PROJECT RESULTS:
- Baseline Cost: ₹{baseline_cost:,.0f}/day
- Optimized Cost: ₹{optimized_cost:,.0f}/day
- Daily Savings: ₹{daily_savings:,.0f} ({savings_pct:.1f}%)
- Monthly Savings Projection: ₹{monthly_savings:,.0f}
- Annual Savings Projection: ₹{annual_savings:,.0f}

OPERATIONAL IMPROVEMENTS:
- Distance Reduction: {distance_saved_pct:.1f}%
- Vehicle Reduction: {vehicles_saved} fewer vehicles needed
- CO2 Reduction: {co2_saved:.1f} kg/day

DELIVERY COVERAGE:
- Total Delivery Points: {total_points}
- Successfully Served: {points_served}
- Service Rate: {service_rate:.1f}%

Create a 5-7 bullet point executive summary suitable for C-level presentation,
followed by a single "Bottom Line" statement."""
    )


class AIInsightsGenerator:
    """
    AI-powered insights generator for delivery route optimization.
    
    Uses LiteLLM to provide natural language explanations, recommendations,
    and interactive Q&A capabilities for VRP solutions.
    
    Attributes:
        model (str): LLM model identifier
        api_key (str): API key for the model provider
        prompts (PromptLibrary): Prompt templates
        
    Example:
        >>> ai = AIInsightsGenerator(model="gpt-3.5-turbo")
        >>> summary = ai.generate_route_summary(optimized, baseline, savings)
        >>> print(summary)
    """
    
    # Supported models with their providers
    SUPPORTED_MODELS = {
        'gpt-3.5-turbo': 'openai',
        'gpt-4': 'openai',
        'gpt-4-turbo': 'openai',
        'gpt-4o': 'openai',
        'gpt-4o-mini': 'openai',
        'claude-3-opus': 'anthropic',
        'claude-3-sonnet': 'anthropic',
        'claude-3-haiku': 'anthropic',
        'claude-3-5-sonnet': 'anthropic',
        'gemini-pro': 'google',
        'gemini-1.5-pro': 'google',
        'mistral-large': 'mistral',
        'mixtral-8x7b': 'mistral',
    }
    
    # Default configuration
    DEFAULT_MODEL = "gpt-3.5-turbo"
    DEFAULT_TEMPERATURE = 0.7
    DEFAULT_MAX_TOKENS = 1000
    
    def __init__(
        self,
        api_key: Optional[str] = None,
        model: str = DEFAULT_MODEL,
        temperature: float = DEFAULT_TEMPERATURE,
        max_tokens: int = DEFAULT_MAX_TOKENS
    ):
        """
        Initialize the AI insights generator.
        
        Args:
            api_key: API key for the model provider. If None, looks for
                environment variables (OPENAI_API_KEY, ANTHROPIC_API_KEY, etc.)
            model: Model identifier (e.g., 'gpt-3.5-turbo', 'claude-3-sonnet')
            temperature: Sampling temperature (0-1). Lower = more deterministic
            max_tokens: Maximum tokens in response
        """
        self.model = model
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.prompts = PromptLibrary()
        
        # Handle API key
        if api_key:
            self.api_key = api_key
            # Set appropriate environment variable
            if 'gpt' in model.lower():
                os.environ['OPENAI_API_KEY'] = api_key
            elif 'claude' in model.lower():
                os.environ['ANTHROPIC_API_KEY'] = api_key
        else:
            self.api_key = self._get_api_key_from_env()
        
        # Check availability
        self.is_available = LITELLM_AVAILABLE and bool(self.api_key)
        
        if not LITELLM_AVAILABLE:
            print("Warning: LiteLLM not installed. Using fallback responses.")
            print("Install with: pip install litellm")
        elif not self.api_key:
            print("Warning: No API key found. Using fallback responses.")
            print("Set OPENAI_API_KEY or ANTHROPIC_API_KEY environment variable.")
    
    def _get_api_key_from_env(self) -> Optional[str]:
        """Get API key from environment based on model."""
        env_vars = [
            'OPENAI_API_KEY',
            'ANTHROPIC_API_KEY', 
            'GOOGLE_API_KEY',
            'MISTRAL_API_KEY',
            'LITELLM_API_KEY'
        ]
        
        for var in env_vars:
            key = os.getenv(var)
            if key:
                return key
        return None
    
    def _call_llm(
        self,
        prompt: str,
        system_prompt: Optional[str] = None,
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None
    ) -> Tuple[str, bool]:
        """
        Make LLM API call with error handling.
        
        Args:
            prompt: User prompt text
            system_prompt: Optional system prompt for context
            temperature: Override default temperature
            max_tokens: Override default max tokens
            
        Returns:
            Tuple of (response_text, success_flag)
        """
        if not self.is_available:
            return "", False
        
        try:
            messages = []
            
            if system_prompt:
                messages.append({
                    "role": "system",
                    "content": system_prompt
                })
            
            messages.append({
                "role": "user",
                "content": prompt
            })
            
            response = completion(
                model=self.model,
                messages=messages,
                temperature=temperature or self.temperature,
                max_tokens=max_tokens or self.max_tokens
            )
            
            return response.choices[0].message.content, True
            
        except Exception as e:
            print(f"LLM API Error: {str(e)}")
            return "", False
    
    def _format_route_summary(self, routes: Dict[str, Any]) -> str:
        """Format route details for prompt context."""
        route_data = routes.get('routes', {})
        
        if not route_data:
            return "No route data available."
        
        lines = []
        for vehicle_id, info in list(route_data.items())[:10]:  # Limit to 10 vehicles
            stops = len(info.get('stops', []))
            distance = info.get('total_distance_km', 0)
            util = info.get('capacity_utilization', 0)
            lines.append(f"- {vehicle_id}: {stops} stops, {distance:.1f} km, {util:.0f}% utilization")
        
        if len(route_data) > 10:
            lines.append(f"... and {len(route_data) - 10} more vehicles")
        
        return "\n".join(lines)
    
    def _format_utilization_breakdown(self, routes: Dict[str, Any]) -> str:
        """Format utilization breakdown for prompt context."""
        route_data = routes.get('routes', {})
        
        if not route_data:
            return "No utilization data."
        
        # Categorize by utilization
        categories = {'High (>80%)': 0, 'Medium (50-80%)': 0, 'Low (<50%)': 0}
        
        for info in route_data.values():
            util = info.get('capacity_utilization', 0)
            if util >= 80:
                categories['High (>80%)'] += 1
            elif util >= 50:
                categories['Medium (50-80%)'] += 1
            else:
                categories['Low (<50%)'] += 1
        
        lines = [f"- {cat}: {count} vehicles" for cat, count in categories.items()]
        return "\n".join(lines)
    
    def _format_point_context(
        self,
        points_df: Any,
        routes: Dict[str, Any],
        max_points: int = 20
    ) -> str:
        """Format delivery point context for prompt."""
        if points_df is None:
            return "Delivery point details not available."
        
        # Get assigned points from routes
        assigned = set()
        point_to_vehicle = {}
        
        for vehicle_id, info in routes.get('routes', {}).items():
            for stop_num, point_id in enumerate(info.get('stops', []), 1):
                assigned.add(point_id)
                point_to_vehicle[point_id] = (vehicle_id, stop_num)
        
        lines = []
        count = 0
        
        for _, row in points_df.iterrows():
            if count >= max_points:
                break
                
            point_id = row.get('id', 'Unknown')
            demand = row.get('demand', 0)
            priority = row.get('priority', 'N/A')
            
            assignment = point_to_vehicle.get(point_id)
            if assignment:
                vehicle_id, stop_num = assignment
                lines.append(f"- {point_id}: Demand={demand}, Priority={priority}, "
                           f"Assigned to {vehicle_id} (Stop #{stop_num})")
            else:
                lines.append(f"- {point_id}: Demand={demand}, Priority={priority}, UNASSIGNED")
            
            count += 1
        
        if len(points_df) > max_points:
            lines.append(f"... and {len(points_df) - max_points} more points")
        
        return "\n".join(lines)
    
    def generate_route_summary(
        self,
        optimized: Dict[str, Any],
        baseline: Dict[str, Any],
        savings: Dict[str, Any],
        baseline_metrics: Optional[Dict[str, Any]] = None,
        optimized_metrics: Optional[Dict[str, Any]] = None
    ) -> str:
        """
        Generate a natural language summary of optimization results.
        
        Args:
            optimized: Optimized routes dictionary
            baseline: Baseline routes dictionary
            savings: Savings calculations dictionary
            baseline_metrics: Optional detailed baseline metrics
            optimized_metrics: Optional detailed optimized metrics
            
        Returns:
            Human-readable summary string
        """
        # Extract metrics
        baseline_distance = baseline.get('total_distance', 0)
        optimized_distance = optimized.get('total_distance', 0)
        baseline_vehicles = baseline.get('total_vehicles_used', 0)
        optimized_vehicles = optimized.get('total_vehicles_used', 0)
        
        # Get additional metrics if available
        baseline_time = baseline_metrics.get('total_time_hours', 0) if baseline_metrics else baseline_distance / 40
        optimized_time = optimized_metrics.get('total_time_hours', 0) if optimized_metrics else optimized_distance / 40
        baseline_cost = baseline_metrics.get('fuel_cost_inr', 0) if baseline_metrics else baseline_distance * 12.5
        optimized_cost = optimized_metrics.get('fuel_cost_inr', 0) if optimized_metrics else optimized_distance * 12.5
        
        # Get savings
        distance_saved = savings.get('distance_saved_km', baseline_distance - optimized_distance)
        distance_saved_pct = savings.get('distance_saved_percent', 0)
        cost_saved = savings.get('cost_saved_inr', baseline_cost - optimized_cost)
        cost_saved_pct = savings.get('cost_saved_percent', 0)
        co2_saved = savings.get('co2_saved_kg', 0)
        time_saved = savings.get('time_saved_hours', baseline_time - optimized_time)
        
        total_points = len(baseline.get('unassigned_points', [])) + \
                      sum(len(r.get('stops', [])) for r in optimized.get('routes', {}).values())
        points_served = total_points - len(optimized.get('unassigned_points', []))
        
        # Format prompt
        prompt = self.prompts.ROUTE_SUMMARY.user.format(
            baseline_distance=baseline_distance,
            baseline_vehicles=baseline_vehicles,
            baseline_time=baseline_time,
            baseline_cost=baseline_cost,
            optimized_distance=optimized_distance,
            optimized_vehicles=optimized_vehicles,
            optimized_time=optimized_time,
            optimized_cost=optimized_cost,
            distance_saved=distance_saved,
            distance_saved_pct=distance_saved_pct,
            cost_saved=cost_saved,
            cost_saved_pct=cost_saved_pct,
            co2_saved=co2_saved,
            time_saved=time_saved,
            total_points=total_points,
            points_served=points_served
        )
        
        response, success = self._call_llm(
            prompt,
            system_prompt=self.prompts.ROUTE_SUMMARY.system
        )
        
        if success:
            return response
        else:
            return self.get_fallback_summary(savings)
    
    def explain_savings(
        self,
        savings: Dict[str, Any],
        optimized: Dict[str, Any],
        baseline: Optional[Dict[str, Any]] = None,
        baseline_metrics: Optional[Dict[str, Any]] = None,
        optimized_metrics: Optional[Dict[str, Any]] = None
    ) -> str:
        """
        Explain why the optimized route is more efficient.
        
        Args:
            savings: Savings calculations
            optimized: Optimized routes
            baseline: Optional baseline routes
            baseline_metrics: Optional baseline metrics
            optimized_metrics: Optional optimized metrics
            
        Returns:
            Explanation of efficiency improvements
        """
        # Calculate averages
        opt_routes = optimized.get('routes', {})
        opt_distances = [r.get('total_distance_km', 0) for r in opt_routes.values()]
        opt_utils = [r.get('capacity_utilization', 0) for r in opt_routes.values()]
        
        avg_optimized_route = sum(opt_distances) / len(opt_distances) if opt_distances else 0
        optimized_util = sum(opt_utils) / len(opt_utils) if opt_utils else 0
        
        baseline_distance = savings.get('baseline_total', {}).get('total_distance_km', 0) or \
                           (baseline.get('total_distance', 0) if baseline else 0)
        optimized_distance = optimized.get('total_distance', 0)
        
        # Estimate baseline averages
        base_vehicles = baseline.get('total_vehicles_used', 0) if baseline else optimized.get('total_vehicles_used', 0)
        avg_baseline_route = baseline_distance / base_vehicles if base_vehicles > 0 else 0
        baseline_util = savings.get('baseline_total', {}).get('avg_utilization_percent', 0) or 70
        
        prompt = self.prompts.SAVINGS_EXPLANATION.user.format(
            baseline_distance=baseline_distance,
            optimized_distance=optimized_distance,
            distance_saved_pct=savings.get('distance_saved_percent', 0),
            baseline_vehicles=base_vehicles,
            optimized_vehicles=optimized.get('total_vehicles_used', 0),
            avg_baseline_route=avg_baseline_route,
            avg_optimized_route=avg_optimized_route,
            baseline_util=baseline_util,
            optimized_util=optimized_util,
            route_summary=self._format_route_summary(optimized)
        )
        
        response, success = self._call_llm(
            prompt,
            system_prompt=self.prompts.SAVINGS_EXPLANATION.system
        )
        
        if success:
            return response
        else:
            return self.get_fallback_savings_explanation(savings)
    
    def generate_recommendations(
        self,
        routes: Dict[str, Any],
        delivery_points_df: Any = None,
        metrics: Optional[Dict[str, Any]] = None
    ) -> str:
        """
        Generate actionable recommendations for further improvements.
        
        Args:
            routes: Current routes dictionary
            delivery_points_df: Optional delivery points DataFrame
            metrics: Optional metrics dictionary
            
        Returns:
            List of recommendations with estimated impact
        """
        route_data = routes.get('routes', {})
        
        # Calculate statistics
        total_distance = routes.get('total_distance', 0)
        vehicles_used = routes.get('total_vehicles_used', 0)
        unassigned_count = len(routes.get('unassigned_points', []))
        
        utilizations = [r.get('capacity_utilization', 0) for r in route_data.values()]
        avg_utilization = sum(utilizations) / len(utilizations) if utilizations else 0
        
        stops_per_vehicle = [len(r.get('stops', [])) for r in route_data.values()]
        avg_stops = sum(stops_per_vehicle) / len(stops_per_vehicle) if stops_per_vehicle else 0
        
        # Format route details
        route_details = []
        for vid, info in list(route_data.items())[:8]:
            route_details.append(
                f"{vid}: {len(info.get('stops', []))} stops, "
                f"{info.get('total_distance_km', 0):.1f} km, "
                f"{info.get('capacity_utilization', 0):.0f}% util"
            )
        
        prompt = self.prompts.RECOMMENDATIONS.user.format(
            total_distance=total_distance,
            vehicles_used=vehicles_used,
            avg_utilization=avg_utilization,
            unassigned_count=unassigned_count,
            avg_stops=avg_stops,
            utilization_breakdown=self._format_utilization_breakdown(routes),
            route_details="\n".join(route_details) if route_details else "No route details available",
            time_window="6:00 AM - 10:00 PM"
        )
        
        response, success = self._call_llm(
            prompt,
            system_prompt=self.prompts.RECOMMENDATIONS.system,
            max_tokens=1200
        )
        
        if success:
            return response
        else:
            return self.get_fallback_recommendations(routes)
    
    def answer_route_question(
        self,
        question: str,
        routes: Dict[str, Any],
        delivery_points_df: Any = None
    ) -> str:
        """
        Answer a natural language question about the routes.
        
        Args:
            question: User's question
            routes: Routes dictionary
            delivery_points_df: Optional delivery points DataFrame
            
        Returns:
            Answer to the question based on route data
        """
        route_data = routes.get('routes', {})
        
        # Build context
        route_context_lines = []
        for vehicle_id, info in route_data.items():
            stops = info.get('stops', [])
            route_context_lines.append(
                f"{vehicle_id}:\n"
                f"  Stops: {', '.join(stops[:10])}" + 
                (f"... (+{len(stops)-10} more)" if len(stops) > 10 else "") + "\n"
                f"  Distance: {info.get('total_distance_km', 0):.1f} km\n"
                f"  Demand Served: {info.get('total_demand', 0)}\n"
                f"  Capacity: {info.get('vehicle_capacity', 0)}\n"
                f"  Utilization: {info.get('capacity_utilization', 0):.1f}%"
            )
        
        route_context = "\n\n".join(route_context_lines[:10])  # Limit for token efficiency
        
        # Format point context
        point_context = self._format_point_context(delivery_points_df, routes, max_points=15)
        
        # Calculate stats
        total_distance = routes.get('total_distance', 0)
        total_vehicles = len(route_data)
        total_points = sum(len(r.get('stops', [])) for r in route_data.values())
        utilizations = [r.get('capacity_utilization', 0) for r in route_data.values()]
        avg_utilization = sum(utilizations) / len(utilizations) if utilizations else 0
        
        prompt = self.prompts.QUESTION_ANSWER.user.format(
            question=question,
            route_context=route_context,
            point_context=point_context,
            total_distance=total_distance,
            total_vehicles=total_vehicles,
            total_points=total_points,
            avg_utilization=avg_utilization
        )
        
        response, success = self._call_llm(
            prompt,
            system_prompt=self.prompts.QUESTION_ANSWER.system
        )
        
        if success:
            return response
        else:
            return self._get_fallback_qa_response(question, routes)
    
    def generate_executive_brief(
        self,
        baseline_metrics: Dict[str, Any],
        optimized_metrics: Dict[str, Any],
        savings: Dict[str, Any],
        total_points: int
    ) -> str:
        """
        Generate an executive-level briefing on optimization results.
        
        Args:
            baseline_metrics: Baseline solution metrics
            optimized_metrics: Optimized solution metrics
            savings: Savings calculations
            total_points: Total number of delivery points
            
        Returns:
            Executive summary with financial projections
        """
        baseline_cost = baseline_metrics.get('fuel_cost_inr', 0)
        optimized_cost = optimized_metrics.get('fuel_cost_inr', 0)
        daily_savings = savings.get('cost_saved_inr', baseline_cost - optimized_cost)
        savings_pct = savings.get('cost_saved_percent', 0)
        
        # Project savings
        monthly_savings = daily_savings * 26  # Assuming 26 working days
        annual_savings = monthly_savings * 12
        
        points_served = optimized_metrics.get('points_served', total_points)
        service_rate = (points_served / total_points * 100) if total_points > 0 else 100
        
        prompt = self.prompts.EXECUTIVE_BRIEF.user.format(
            baseline_cost=baseline_cost,
            optimized_cost=optimized_cost,
            daily_savings=daily_savings,
            savings_pct=savings_pct,
            monthly_savings=monthly_savings,
            annual_savings=annual_savings,
            distance_saved_pct=savings.get('distance_saved_percent', 0),
            vehicles_saved=savings.get('vehicles_saved', 0),
            co2_saved=savings.get('co2_saved_kg', 0),
            total_points=total_points,
            points_served=points_served,
            service_rate=service_rate
        )
        
        response, success = self._call_llm(
            prompt,
            system_prompt=self.prompts.EXECUTIVE_BRIEF.system
        )
        
        if success:
            return response
        else:
            return self.get_fallback_executive_brief(savings, baseline_cost, optimized_cost)
    
    # ==================== Fallback Methods ====================
    
    def get_fallback_summary(self, savings: Dict[str, Any]) -> str:
        """
        Generate fallback summary when API is unavailable.
        
        Args:
            savings: Savings dictionary
            
        Returns:
            Pre-formatted summary string
        """
        distance_saved = savings.get('distance_saved_km', 0)
        distance_pct = savings.get('distance_saved_percent', 0)
        cost_saved = savings.get('cost_saved_inr', 0)
        co2_saved = savings.get('co2_saved_kg', 0)
        vehicles_saved = savings.get('vehicles_saved', 0)
        
        return f"""
📊 **Route Optimization Summary**

The route optimization process has successfully improved delivery efficiency:

**Key Achievements:**
• **Distance Reduction:** {distance_saved:.1f} km saved ({distance_pct:.1f}% improvement)
• **Cost Savings:** ₹{cost_saved:,.0f} in fuel costs
• **Environmental Impact:** {co2_saved:.1f} kg CO2 emissions reduced
• **Fleet Efficiency:** {vehicles_saved} fewer vehicles needed

**How It Works:**
The optimization algorithm consolidated deliveries by grouping geographically 
proximate points and sequencing stops to minimize backtracking. This approach 
ensures each vehicle travels the shortest possible route while respecting 
capacity constraints.

**Business Impact:**
These savings compound over time. Projected monthly savings could reach 
₹{cost_saved * 26:,.0f}, translating to approximately ₹{cost_saved * 312:,.0f} 
annually, while also reducing your carbon footprint.

*Note: This is a template summary. Enable LLM integration for AI-generated insights.*
"""
    
    def get_fallback_savings_explanation(self, savings: Dict[str, Any]) -> str:
        """Generate fallback savings explanation."""
        return f"""
📈 **Why the Optimized Route is Better**

The optimized routes achieve a {savings.get('distance_saved_percent', 0):.1f}% 
reduction in total travel distance through several key improvements:

**1. Geographic Clustering**
Deliveries are grouped by proximity, ensuring vehicles serve nearby points 
before moving to the next area, eliminating wasteful cross-city trips.

**2. Improved Vehicle Utilization**
Each vehicle is loaded closer to capacity, meaning fewer vehicles are needed 
to serve the same number of delivery points.

**3. Optimized Sequencing**
Within each cluster, stops are ordered to minimize the distance between 
consecutive deliveries, reducing zigzag patterns.

**4. Reduced Empty Miles**
Routes are designed so vehicles return to the depot via efficient paths, 
minimizing "deadhead" or empty-vehicle travel.

*Enable LLM integration for detailed AI-powered analysis.*
"""
    
    def get_fallback_recommendations(self, routes: Dict[str, Any]) -> str:
        """Generate fallback recommendations."""
        route_data = routes.get('routes', {})
        utilizations = [r.get('capacity_utilization', 0) for r in route_data.values()]
        avg_util = sum(utilizations) / len(utilizations) if utilizations else 0
        
        recommendations = [
            "**1. Fleet Right-Sizing** (High Impact)",
            f"   Current average utilization is {avg_util:.0f}%. Consider adjusting "
            "fleet composition to better match delivery volumes.",
            "",
            "**2. Dynamic Time Windows** (Medium Impact)",
            "   Implement flexible delivery windows to allow better route optimization "
            "and reduce time constraint conflicts.",
            "",
            "**3. Hub-and-Spoke Model** (High Impact)",
            "   For distant deliveries, consider establishing satellite hubs to reduce "
            "long-distance travel from the main depot.",
            "",
            "**4. Real-Time Reoptimization** (Medium Impact)",
            "   Implement systems to reoptimize routes during the day based on actual "
            "conditions and cancellations.",
            "",
            "**5. Driver Training** (Low Impact)",
            "   Train drivers on efficient driving practices to improve actual vs. "
            "planned route performance."
        ]
        
        return "\n".join(recommendations) + "\n\n*Enable LLM for AI-powered recommendations.*"
    
    def _get_fallback_qa_response(
        self,
        question: str,
        routes: Dict[str, Any]
    ) -> str:
        """Generate fallback Q&A response."""
        route_data = routes.get('routes', {})
        
        # Try to provide basic answers for common questions
        question_lower = question.lower()
        
        if 'vehicle' in question_lower and any(vid.lower() in question_lower for vid in route_data.keys()):
            # Question about specific vehicle
            for vid, info in route_data.items():
                if vid.lower() in question_lower:
                    return f"""
**{vid} Route Details:**
- Stops: {len(info.get('stops', []))}
- Distance: {info.get('total_distance_km', 0):.1f} km
- Demand Served: {info.get('total_demand', 0)} units
- Capacity Utilization: {info.get('capacity_utilization', 0):.1f}%
- Assigned Points: {', '.join(info.get('stops', [])[:5])}{'...' if len(info.get('stops', [])) > 5 else ''}

*Enable LLM for detailed AI-powered answers.*
"""
        
        if 'total' in question_lower or 'how many' in question_lower:
            return f"""
**Summary Statistics:**
- Total Distance: {routes.get('total_distance', 0):.1f} km
- Total Vehicles Used: {routes.get('total_vehicles_used', 0)}
- Total Delivery Points: {sum(len(r.get('stops', [])) for r in route_data.values())}
- Unassigned Points: {len(routes.get('unassigned_points', []))}

*Enable LLM for AI-powered question answering.*
"""
        
        return f"""
I understand you're asking: "{question}"

Unfortunately, AI-powered Q&A requires an LLM connection which is currently unavailable.

**Available Route Data:**
- {len(route_data)} vehicles with active routes
- {routes.get('total_distance', 0):.1f} km total distance
- {sum(len(r.get('stops', [])) for r in route_data.values())} delivery points assigned

*Set your API key (OPENAI_API_KEY or ANTHROPIC_API_KEY) for AI-powered answers.*
"""
    
    def get_fallback_executive_brief(
        self,
        savings: Dict[str, Any],
        baseline_cost: float,
        optimized_cost: float
    ) -> str:
        """Generate fallback executive brief."""
        daily_savings = savings.get('cost_saved_inr', baseline_cost - optimized_cost)
        
        return f"""
📋 **Executive Summary: Route Optimization Results**

**Financial Impact:**
• Daily Cost Reduction: ₹{daily_savings:,.0f} ({savings.get('cost_saved_percent', 0):.1f}%)
• Projected Monthly Savings: ₹{daily_savings * 26:,.0f}
• Projected Annual Savings: ₹{daily_savings * 312:,.0f}

**Operational Improvements:**
• {savings.get('distance_saved_percent', 0):.1f}% reduction in total travel distance
• {savings.get('vehicles_saved', 0)} fewer vehicles required
• {savings.get('co2_saved_kg', 0):.1f} kg daily CO2 reduction

**Bottom Line:**
Route optimization delivers immediate cost savings while improving service 
efficiency and reducing environmental impact. ROI is achieved from day one 
with no additional capital investment required.

*Enable LLM integration for AI-generated executive insights.*
"""
    
    def check_availability(self) -> Dict[str, Any]:
        """
        Check if AI features are available and configured.
        
        Returns:
            Dictionary with availability status and details
        """
        return {
            'available': self.is_available,
            'litellm_installed': LITELLM_AVAILABLE,
            'api_key_configured': bool(self.api_key),
            'model': self.model,
            'fallback_enabled': True,
            'message': 'AI insights available' if self.is_available else 
                      'Using fallback responses (install litellm and set API key for AI features)'
        }


def main():
    """
    Main function demonstrating AI insights generation.
    """
    print("=" * 70)
    print("   AI Route Insights Demo")
    print("   Using LiteLLM for Natural Language Generation")
    print("=" * 70)
    print()
    
    # Check for dependencies
    try:
        from data_generator import LogisticsDataGenerator
    except ImportError:
        print("Error: data_generator.py not found.")
        return
    
    # Generate test data
    print("1. Generating test data...")
    generator = LogisticsDataGenerator(seed=42)
    data = generator.generate_all()
    print(f"   Created {len(data['delivery_points'])} delivery points")
    
    # Create baseline solution
    print("\n2. Creating baseline solution...")
    import time
    
    delivery_points = data['delivery_points']
    vehicles = data['vehicles'].sort_values('capacity', ascending=False)
    distance_matrix = data['distance_matrix']
    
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
        'computation_time_sec': 0.1
    }
    
    # Simulate optimized (15% better)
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
    
    print(f"   Baseline: {baseline['total_distance']:.1f} km")
    print(f"   Optimized: {optimized['total_distance']:.1f} km")
    
    # Calculate metrics and savings
    print("\n3. Calculating metrics...")
    
    # Simple metrics calculation
    baseline_fuel = baseline['total_distance'] / 8  # 8 km/L
    optimized_fuel = optimized['total_distance'] / 8
    baseline_cost = baseline_fuel * 100
    optimized_cost = optimized_fuel * 100
    
    baseline_metrics = {
        'total_distance_km': baseline['total_distance'],
        'total_time_hours': baseline['total_distance'] / 40,
        'fuel_consumption_liters': baseline_fuel,
        'fuel_cost_inr': baseline_cost,
        'co2_emissions_kg': baseline_fuel * 2.3,
        'vehicles_used': baseline['total_vehicles_used'],
        'avg_utilization_percent': 75
    }
    
    optimized_metrics = {
        'total_distance_km': optimized['total_distance'],
        'total_time_hours': optimized['total_distance'] / 40,
        'fuel_consumption_liters': optimized_fuel,
        'fuel_cost_inr': optimized_cost,
        'co2_emissions_kg': optimized_fuel * 2.3,
        'vehicles_used': optimized['total_vehicles_used'],
        'avg_utilization_percent': 80
    }
    
    savings = {
        'distance_saved_km': baseline['total_distance'] - optimized['total_distance'],
        'distance_saved_percent': 15.0,
        'time_saved_hours': (baseline['total_distance'] - optimized['total_distance']) / 40,
        'time_saved_percent': 15.0,
        'fuel_saved_liters': baseline_fuel - optimized_fuel,
        'fuel_saved_percent': 15.0,
        'cost_saved_inr': baseline_cost - optimized_cost,
        'cost_saved_percent': 15.0,
        'co2_saved_kg': (baseline_fuel - optimized_fuel) * 2.3,
        'co2_saved_percent': 15.0,
        'vehicles_saved': 0,
        'baseline_total': baseline_metrics,
        'optimized_total': optimized_metrics
    }
    
    print(f"   Savings: {savings['distance_saved_km']:.1f} km ({savings['distance_saved_percent']:.1f}%)")
    
    # Initialize AI Insights Generator
    print("\n4. Initializing AI Insights Generator...")
    ai = AIInsightsGenerator(model="gpt-3.5-turbo")
    
    status = ai.check_availability()
    print(f"   Status: {status['message']}")
    
    # Generate insights (will use fallbacks if API unavailable)
    print("\n" + "=" * 70)
    print("AI ROUTE SUMMARY")
    print("=" * 70)
    summary = ai.generate_route_summary(optimized, baseline, savings, 
                                        baseline_metrics, optimized_metrics)
    print(summary)
    
    print("\n" + "=" * 70)
    print("AI SAVINGS EXPLANATION")
    print("=" * 70)
    explanation = ai.explain_savings(savings, optimized, baseline, 
                                    baseline_metrics, optimized_metrics)
    print(explanation)
    
    print("\n" + "=" * 70)
    print("AI RECOMMENDATIONS")
    print("=" * 70)
    recommendations = ai.generate_recommendations(optimized, delivery_points)
    print(recommendations)
    
    print("\n" + "=" * 70)
    print("AI QUESTION ANSWERING")
    print("=" * 70)
    question = "Why is VEH_001 assigned to so many stops?"
    print(f"Q: {question}")
    answer = ai.answer_route_question(question, optimized, delivery_points)
    print(f"A: {answer}")
    
    print("\n" + "=" * 70)
    print("AI EXECUTIVE BRIEF")
    print("=" * 70)
    brief = ai.generate_executive_brief(baseline_metrics, optimized_metrics, 
                                        savings, len(delivery_points))
    print(brief)
    
    print("\n" + "=" * 70)
    print("✅ AI Insights Demo Complete!")
    print("=" * 70)
    
    return ai, savings


if __name__ == "__main__":
    main()