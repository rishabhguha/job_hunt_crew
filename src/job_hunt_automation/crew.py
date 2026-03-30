from crewai import Agent, Crew, Process, Task
from crewai.project import CrewBase, agent, crew, task
from crewai.agents.agent_builder.base_agent import BaseAgent
from crewai_tools import SerperDevTool, FirecrawlScrapeWebsiteTool, FirecrawlCrawlWebsiteTool
# If you want to run a snippet of code before or after the crew starts,
# you can use the @before_kickoff and @after_kickoff decorators
# https://docs.crewai.com/concepts/crews#example-crew-class-with-decorators

@CrewBase
class JobHuntAutomation():
    """JobHuntAutomation crew"""

    agents: list[BaseAgent]
    tasks: list[Task]

    search_tool = SerperDevTool()
    scrape_tool = FirecrawlScrapeWebsiteTool(
        page_options={
            "onlyMainContent": True   # strips navs/footers, keeps job content
        }
    )

    crawl_tool = FirecrawlCrawlWebsiteTool(
        crawler_options={
            "limit": 20,              # max pages per careers site
            "maxDepth": 3,            # don't go too deep
            "mode": "fast",           # 4x faster; fine for most careers pages
        },
        page_options={
            "onlyMainContent": True
        }
    )

    # Learn more about YAML configuration files here:
    # Agents: https://docs.crewai.com/concepts/agents#yaml-configuration-recommended
    # Tasks: https://docs.crewai.com/concepts/tasks#yaml-configuration-recommended
    
    # If you would like to add tools to your agents, you can learn more about it here:
    # https://docs.crewai.com/concepts/agents#agent-tools
    @agent
    def company_researcher(self) -> Agent:
        return Agent(
            config=self.agents_config['company_researcher'], # type: ignore[index]
            tools=[self.search_tool, self.scrape_tool],
            verbose=True
        )

    @agent
    def job_opening_scout(self) -> Agent:
        return Agent(
            config=self.agents_config['job_opening_scout'], # type: ignore[index]
            tools=[self.search_tool, self.scrape_tool, self.crawl_tool],
            verbose=True
        )
    
    @agent
    def job_report_compiler(self) -> Agent:
        return Agent(
            config=self.agents_config['job_report_compiler'], # type: ignore[index]
            tools=[self.scrape_tool],
            verbose=True
        )

    # To learn more about structured task outputs,
    # task dependencies, and task callbacks, check out the documentation:
    # https://docs.crewai.com/concepts/tasks#overview-of-a-task
    @task
    def research_companies_task(self) -> Task:
        return Task(
            config=self.tasks_config['research_companies_task'], # type: ignore[index]
        )

    @task
    def job_search_task(self) -> Task:
        return Task(
            config=self.tasks_config['job_search_task'], # type: ignore[index]
            output_file='report.md'
        )
        
    @task
    def compile_report_task(self) -> Task:
        return Task(
            config=self.tasks_config['compile_report_task'], # type: ignore[index]
            output_file='report.md'
        )

    @crew
    def crew(self) -> Crew:
        """Creates the JobHuntAutomation crew"""
        # To learn how to add knowledge sources to your crew, check out the documentation:
        # https://docs.crewai.com/concepts/knowledge#what-is-knowledge

        return Crew(
            agents=self.agents, # Automatically created by the @agent decorator
            tasks=self.tasks, # Automatically created by the @task decorator
            process=Process.sequential,
            verbose=True,
            # process=Process.hierarchical, # In case you wanna use that instead https://docs.crewai.com/how-to/Hierarchical/
        )
